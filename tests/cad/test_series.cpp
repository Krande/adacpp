// Many tools cut out of one solid (src/kernel/series.h). Built with the exact kernel of the native module and with
// none; run by tests/cad/run.sh.
#include <algorithm>
#include <array>
#include <cmath>
#include <cstdio>
#include <functional>
#include <string>

#include "../../src/kernel/cut.h"
#include "../../src/kernel/series.h"
#include "kernel_solids.h"

using namespace solids;
using namespace adacpp::kernel;
using Code = Error::Code;
using Way = SeriesResult::Way;

static int g_fail = 0;
static std::string g_test;
static void check(bool ok, const std::string &what) {
    if (ok)
        return;
    std::printf("FAIL %s: %s\n", g_test.c_str(), what.c_str());
    ++g_fail;
}
static void near(double got, double want, double part, const std::string &what) {
    char text[80];
    std::snprintf(text, sizeof text, ": %.10g, expected %.10g", got, want);
    check(std::abs(got - want) <= part * std::max(std::abs(want), 1e-300), what + text);
}
static SeriesOptions options(double tolerance = 0, Check level = Check::Usual) {
    SeriesOptions o;
    o.tolerance = tolerance;
    o.check = level;
    return o;
}
static size_t faces(const Solid &s) {
    size_t n = 0;
    for_each_face(s, [&](const auto &) { ++n; });
    return n;
}
static Solid together(std::initializer_list<Solid> all) {
    Solid out;
    for (const Solid &s : all)
        out.pieces.insert(out.pieces.end(), s.pieces.begin(), s.pieces.end());
    return out;
}

// Another kernel with its calls counted, and one of them spoilt if that is wanted.
struct Counting : Kernel {
    const Kernel &k;
    mutable size_t in = 0, out = 0, cuts = 0, finishes = 0, booleans = 0;
    std::function<Outcome<Checked>(const Counting &, const Shape &, const std::vector<Shape> &, double, bool)> instead;

    explicit Counting(const Kernel &other) : k(other) {}
    const char *name() const override {
        return "counting";
    }
    size_t calls() const {
        return in + out + cuts + finishes + booleans;
    }
    Outcome<Checked> passed(const Outcome<Checked> &r) const {
        return r ? Outcome<Checked>(Checked{wrap(r->shape), r->doubt, r->kept_split}) : r.error();
    }
    Outcome<Checked> cut_as_it_is(const Shape &a, const std::vector<Shape> &tools, double tolerance,
                                  bool check_it) const {
        std::vector<Shape> theirs;
        for (const Shape &t : tools)
            theirs.push_back(open<Shape>(t));
        return passed(k.subtract(open<Shape>(a), theirs, tolerance, check_it));
    }

private:
    Outcome<Shape> do_take_in(const Solid &s, double tolerance) const override {
        ++in;
        const auto r = k.take_in(s, tolerance);
        return r ? Outcome<Shape>(wrap(*r)) : r.error();
    }
    Outcome<Solid> do_give_back(const Shape &s) const override {
        ++out;
        return k.give_back(open<Shape>(s));
    }
    Outcome<double> do_volume(const Shape &s) const override {
        return k.volume(open<Shape>(s));
    }
    Outcome<std::vector<Shape>> do_boolean(const Shape &, const Shape &, const std::vector<Op> &,
                                           double) const override {
        ++booleans;
        return lacking();
    }
    Outcome<Checked> do_subtract(const Shape &a, const std::vector<Shape> &tools, double tolerance,
                                 bool check_it) const override {
        ++cuts;
        return instead ? instead(*this, a, tools, tolerance, check_it) : cut_as_it_is(a, tools, tolerance, check_it);
    }
    Outcome<Checked> do_finish(const Shape &s) const override {
        ++finishes;
        return passed(k.finish(open<Shape>(s)));
    }
    static Error lacking() {
        return {Code::NotAvailable, "not here"};
    }
};

static const Solid PLATE = box({0, 0, 0}, {40, 30, 2});
static Solid drill(double x, double y, double r = 1) {
    return cylinder({x, y, -1}, {0, 0, 4}, r);
}
static std::vector<Solid> holes() { // 24 apart from each other
    std::vector<Solid> out;
    for (int i = 0; i < 24; ++i)
        out.push_back(drill(4 + 6 * (i % 6), 4 + 7 * (i / 6)));
    return out;
}

// One conversion of each solid and one back, no mesh, and as few cuts as there are layers of overlapping tools.
static void counts(const Kernel &k) {
    g_test = "counts";
    {
        const Counting c(k);
        const SeriesResult r = cut_all(&c, PLATE, holes(), options());
        check(r.way == Way::Exact && r.checked == Check::Usual, r.not_exact.detail);
        near(r.volume, 2400 - 48 * PI, 1e-9, "volume");
        near(double(faces(r.solid)), 30, 0, "faces");
        check(c.in == 25 && c.out == 1 && c.cuts == 1 && c.finishes == 1 && c.booleans == 0, "calls for a list");
        check(r.pieces == 24 && r.out_of_reach == 0 && r.operations == 1 && r.taken_in == 25 && r.given_back == 1,
              "the counts of a list");
        check(r.meshes == 0 && !r.kept_split, "meshes for a list");
    }
    // Slots that each overlap the one before, in a long row: two operations.
    std::vector<Solid> chain;
    for (int i = 0; i < 20; ++i)
        chain.push_back(box({1.0 + i, 10, -1}, {1.5, 5, 4}));
    const Counting c(k);
    const SeriesResult r = cut_all(&c, PLATE, chain, options());
    check(r.way == Way::Exact, r.not_exact.detail);
    near(r.volume, 2400 - 20.5 * 10, 1e-9, "volume of a chain");
    near(double(faces(r.solid)), 10, 0, "faces of a chain");
    check(c.in == 21 && c.out == 1 && c.cuts == 2 && c.finishes == 1 && r.operations == 2, "calls for a chain");
    check(r.meshes == 0, "meshes for a chain");
    // All through one place: one after another, and still one conversion each way.
    std::vector<Solid> nested;
    for (int i = 0; i < 12; ++i)
        nested.push_back(drill(20 + 0.1 * i, 15, 1 + 0.2 * i));
    const Counting n(k);
    const SeriesResult s = cut_all(&n, PLATE, nested, options());
    check(s.way == Way::Exact, s.not_exact.detail);
    check(n.in == 13 && n.out == 1 && n.cuts == 12 && n.finishes == 1 && s.meshes == 0, "calls for tools in one place");
}

static void levels(const Kernel &k) {
    g_test = "levels";
    const std::vector<Solid> tools = {drill(10, 10), box({10, 10, -1}, {5, 5, 4})};
    const double want = 2400 - 50 - 1.5 * PI;
    Counting c(k);
    SeriesResult r = cut_all(&c, PLATE, tools, options(0, Check::None));
    check(r.way == Way::Exact && r.checked == Check::None && std::isnan(r.volume), "none; " + r.not_exact.detail);
    check(c.finishes == 0 && r.meshes == 0, "none does no more than cut");
    near(*k.volume(*k.take_in(r.solid, 1e-6)), want, 1e-8, "volume, none");
    r = cut_all(&k, PLATE, tools, options());
    check(r.way == Way::Exact && r.checked == Check::Usual && r.meshes == 0 && r.unchecked.empty(), "usual");
    near(r.volume, want, 1e-8, "volume, usual");
    r = cut_all(&k, PLATE, tools, options(0, Check::Full));
    check(r.way == Way::Exact && r.checked == Check::Full && r.meshes == 3 && r.unchecked.empty(),
          "full; " + r.unchecked + r.not_exact.detail);
    near(r.volume, want, 1e-8, "volume, full");
}

// Tools beside the solid: neither converted nor cut. When there is no other, no kernel is asked at all.
static void out_of_reach(const Kernel *k) {
    g_test = "out of reach";
    const std::vector<Solid> beside = {box({50, 0, 0}, {5, 5, 5}), sphere({20, 15, 30}, 5), torus({-20, 0, 0}, 8, 2),
                                       cylinder({0, 0, 3}, {40, 30, 0}, 0.5)};
    for (const Check level : {Check::None, Check::Usual, Check::Full}) {
        const SeriesResult r = cut_all(k, PLATE, beside, options(0, level));
        check(r.way == Way::Exact && r.checked == level && std::isnan(r.volume) && !r.nothing_left, "the solid itself");
        check(r.pieces == 4 && r.out_of_reach == 4 && r.operations + r.taken_in + r.given_back + r.meshes == 0,
              "counts");
        check(faces(r.solid) == 6 && r.solid.pieces[0].outer == PLATE.pieces[0].outer, "faces");
    }
    if (!k)
        return;
    const Counting c(*k);
    cut_all(&c, PLATE, beside, options());
    check(c.calls() == 0, "the kernel was asked");
    std::vector<Solid> with_one = beside;
    with_one.insert(with_one.begin() + 2, drill(10, 10));
    const SeriesResult r = cut_all(&c, PLATE, with_one, options());
    check(c.in == 2 && c.cuts == 1 && r.out_of_reach == 4 && r.taken_in == 2, "only the one within reach");
    near(r.volume, 2400 - 2 * PI, 1e-9, "volume");
    // Between two pieces of the solid, inside the box around both.
    const Solid two = together({box({0, 0, 0}, {1, 1, 1}), box({9, 0, 0}, {1, 1, 1})});
    check(cut_all(k, two, {box({4, 0, 0}, {1, 1, 1})}, options()).out_of_reach == 1, "between two pieces");
}

// The same solid whatever the order of the tools.
static void another_order(const Kernel &k) {
    g_test = "another order";
    std::vector<Solid> tools = {drill(8, 8, 2),   box({8, 8, -1}, {6, 3, 4}),  sphere({14, 11, 2}, 1.5),
                                drill(30, 20, 3), box({29, 1, 1}, {4, 28, 4}), drill(14, 9.5, 1)};
    const SeriesResult first = cut_all(&k, PLATE, tools, options());
    check(first.way == Way::Exact, first.not_exact.detail);
    for (const auto &turn : {std::array<int, 6>{5, 4, 3, 2, 1, 0}, {2, 0, 5, 1, 3, 4}, {3, 5, 1, 4, 0, 2}}) {
        std::vector<Solid> other;
        for (const int i : turn)
            other.push_back(tools[i]);
        const SeriesResult r = cut_all(&k, PLATE, other, options());
        check(r.way == Way::Exact && r.operations == first.operations, r.not_exact.detail);
        near(r.volume, first.volume, 1e-12, "volume");
        near(double(faces(r.solid)), double(faces(first.solid)), 0, "faces");
        // One is the other: neither has anything outside it.
        const auto a = k.take_in(r.solid, 1e-4), b = k.take_in(first.solid, 1e-4);
        const auto common = k.boolean(*a, *b, {Op::Intersection}, 1e-4);
        near(common ? *k.volume((*common)[0]) : 0, first.volume, 1e-6, "common to both");
    }
    // Each on its own operation, in the order given, is the same too.
    Solid step = PLATE;
    for (const Solid &t : tools)
        step = cut_all(&k, step, {t}, options()).solid;
    near(*k.volume(*k.take_in(step, 1e-4)), first.volume, 1e-7, "volume, one series for each tool");
}

// A cylinder that meets a ball and a bar. OCCT 8.0.1 overlooks the ball, without an error: the result is valid and
// its volume possible.
static void overlooked_ball() {
    const Solid post = cylinder({100, 75, 25}, {0, 0, 75}, 37.5), ball = sphere({75, 0, 100}, 50),
                bar = box({95, 70, 0}, {10, 10, 30});
    const struct {
        const char *name;
        std::vector<Solid> tools;
        double volume;
    } ways[] = {
        {"the ball alone", {ball}, 327822.5},
        {"both as one tool", {together({ball, bar})}, 327322.5},
        {"both in a list", {ball, bar}, 327322.5},
        {"the bar first", {bar, ball}, 327322.5},
    };
    for (const Check level : {Check::Usual, Check::Full})
        for (const auto &w : ways) {
            g_test = std::string("an overlooked ball, ") + w.name;
            const SeriesResult r = cut_all(post, w.tools, options(1e-4, level));
            check(r.way != Way::None, r.failure.detail);
            near(r.volume, w.volume, r.way == Way::Exact ? 1e-5 : 2e-2, "volume");
            if (exact_kernel())
                check(r.not_exact.code == Code::CheckFailed && r.way == Way::Mesh, "not noticed");
        }
    if (!exact_kernel())
        return;
    // One after another by the caller's hand, and with nothing checked: the fault is there.
    g_test = "an overlooked ball, step by step";
    const SeriesResult one = cut_all(post, {bar}, options(1e-4));
    check(one.way == Way::Exact, one.not_exact.detail);
    check(cut_all(one.solid, {ball}, options(1e-4)).way == Way::Mesh, "not noticed");
    const SeriesResult blind = cut_all(post, {ball}, options(1e-4, Check::None));
    check(blind.way == Way::Exact, "unchecked");
    if (std::abs(*exact_kernel()->volume(*exact_kernel()->take_in(blind.solid, 1e-4)) / 327822.5 - 1) < 1e-3)
        std::printf("note: the kernel now finds the ball; this test needs another case\n");
}

// An extruded outline with a round nose in a notch, and a cone's frustum that takes the nose off. With this tolerance
// and the cone's seam where it is, OCCT 8.0.1 leaves the solid whole and the frustum's faces standing in it: a valid
// shape without open edges.
static void faces_left_inside(const Kernel &k) {
    g_test = "faces left inside";
    const double w = 347.3246, d = 303.1777, h = 590.357, nose = d / 4;
    const Vec3 up{0, 0, h}, middle{w, d / 2, 0};
    const std::vector<Vec3> p = {{w, d / 2 + nose, 0}, {w, d, 0}, {0, d, 0}, {0, 0, 0}, {w, 0, 0},
                                 {w, d / 2 - nose, 0}};
    const Frame low = Frame::from_axis_ref(middle, {0, 0, 1}, {1, 0, 0});
    Frame high = low;
    high.o = middle + up;
    const auto arc = [&](const Frame &f) { return std::make_shared<CircleCurve>(f, nose); };
    Shell s;
    std::vector<OrientedEdgeN> top, bottom;
    for (size_t i = 0; i + 1 < p.size(); ++i) {
        s.push_back(flat({p[i], p[i + 1], p[i + 1] + up, p[i] + up}));
        top.push_back(edge(p[i] + up, p[i + 1] + up));
        bottom.insert(bottom.begin(), edge(p[i + 1], p[i]));
    }
    // Back from the last point to the first through the material, against the circle's sense.
    top.push_back(edge(p[5] + up, p[0] + up, arc(high), false));
    bottom.insert(bottom.begin(), edge(p[0], p[5], arc(low)));
    s.push_back(face(std::make_shared<PlaneSurface>(high), {bound(top)}));
    Frame down = low;
    down.y = down.y * -1.0;
    down.z = down.z * -1.0;
    s.push_back(face(std::make_shared<PlaneSurface>(down), {bound(bottom)}));
    s.push_back(face(std::make_shared<CylinderSurface>(low, nose),
                     {bound({edge(p[5], p[0], arc(low), false), edge(p[0], p[0] + up),
                             edge(p[0] + up, p[5] + up, arc(high)), edge(p[5] + up, p[5])})},
                     false));
    // Made along z and turned, which puts the seam where the fault needs it.
    Solid cone = round({0, 0, 0}, {0, 0, 111.6229}, 146.5611, 48.83922);
    const Vec3 at{227.3242, 297.9218, 539.9607};
    const auto turned = [](const Vec3 &v) { return Vec3{-v.z, v.y, v.x}; };
    const auto place = [&](Frame &f) { f = {turned(f.o) + at, turned(f.x), turned(f.y), turned(f.z)}; };
    std::vector<Curve *> done;
    for_each_face(cone, [&](const auto &f) {
        if (auto *c = dynamic_cast<ConeSurface *>(f->surface.get()))
            place(c->f);
        if (auto *c = dynamic_cast<PlaneSurface *>(f->surface.get()))
            place(c->f);
        for (OrientedEdgeN &e : f->bounds[0].loop->edges) {
            for (Vec3 *q : {&e.start, &e.end, &e.e_start, &e.e_end})
                *q = turned(*q) + at;
            if (e.geometry && std::find(done.begin(), done.end(), e.geometry.get()) == done.end()) {
                place(static_cast<CircleCurve *>(e.geometry.get())->f);
                done.push_back(e.geometry.get());
            }
        }
    });
    const double whole = *k.volume(*k.take_in(one(s), 0.1)), want = 55324035;
    const SeriesResult right = cut_all(one(s), {cone}, options());
    check(right.way == Way::Exact, "at the default tolerance: " + right.not_exact.detail);
    near(right.volume, want, 1e-5, "volume at the default tolerance");
    check(right.retries == 0 && right.at_given_tolerance.code == Code::None, "tried twice without a need");
    check(whole > want, "nothing to cut");
    // The larger tolerance is refused, and the usual one then taken. The result names both.
    const Counting c(k);
    const SeriesResult r = cut_all(&c, one(s), {cone}, options(0.1));
    check(r.way == Way::Exact && r.not_exact.code == Code::None, "not tried again: " + r.not_exact.detail);
    check(r.at_given_tolerance.code == Code::CheckFailed &&
              r.at_given_tolerance.detail.find("stands in the material") != std::string::npos,
          "not noticed; " + r.at_given_tolerance.detail);
    check(r.retries == 1 && r.meshes == 0 && r.operations == 2 && c.cuts == 2 && r.taken_in == 4 && c.in == 4 &&
              r.given_back == 1,
          "counts of the second try");
    near(r.tolerance, right.tolerance, 1e-12, "tolerance of the result");
    near(r.volume, want, 1e-5, "volume of the second try");
    // Without a check nothing is noticed: the tool is still in the solid.
    const SeriesResult blind = cut_all(one(s), {cone}, options(0.1, Check::None));
    check(blind.way == Way::Exact && blind.retries == 0, "unchecked");
    if (faces(blind.solid) == faces(right.solid))
        std::printf("note: the kernel now takes the nose off; this test needs another case\n");
}

// When both tolerances fail: two reasons, one mesh, and never the solid that was refused.
static void two_tries(const Kernel &k) {
    g_test = "two tries";
    Counting c(k);
    std::vector<double> tried;
    c.instead = [&](const Counting &me, const Shape &a, const std::vector<Shape> &tools, double t, bool check_it) {
        tried.push_back(t);
        const auto r = me.cut_as_it_is(a, tools, t, check_it);
        return Outcome<Checked>(Checked{r->shape, tried.size() == 1 ? "first" : "second"});
    };
    const SeriesResult r = cut_all(&c, PLATE, {drill(10, 10)}, options(1e-2));
    check(r.way == Way::Mesh && r.solid.pieces.empty() && r.checked == Check::None, "a refused solid came back");
    check(r.at_given_tolerance.detail == "first" && r.not_exact.detail == "second" && r.retries == 1, "reasons");
    check(tried.size() == 2 && tried[0] == 1e-2 && tried[1] < 1e-4 && r.tolerance == tried[1], "tolerances");
    check(r.meshes == 2 && r.operations == 2, "counts");
    near(r.volume, 2400 - 2 * PI, 1e-3, "volume");
    // A tolerance that isn't larger, or none, is tried once.
    for (const double t : {0.0, 1e-7}) {
        tried.clear();
        check(cut_all(&c, PLATE, {drill(10, 10)}, options(t)).retries == 0 && tried.size() == 1, "tried again");
    }
}

// Narrow grooves side by side in a wide plate, slanted so that the box of each meets all others: one cut for each, and
// nothing in the meshes' way of cutting that adds up to an alarm.
static void grooves(const Kernel &k) {
    g_test = "grooves";
    constexpr int N = 40;
    const double size = 820, thick = 0.6, length = size / std::sqrt(2.0);
    std::vector<Solid> tools;
    for (int i = 0; i < N; ++i) {
        const double x = size / 4 + 1.4 * (i - N / 2);
        tools.push_back(cylinder({x, size / 2 - x, thick}, {size / 2, size / 2, 0}, 0.5));
    }
    const SeriesResult r = cut_all(&k, box({0, 0, 0}, {size, size, thick}), tools, options(0, Check::Full));
    check(r.way == Way::Exact && r.checked == Check::Full, "an alarm: " + r.not_exact.detail + r.unchecked);
    check(r.operations == N && r.meshes == N + 1, "counts");
    near(size * size * thick - r.volume, N * PI / 8 * length, 1e-6, "volume of the grooves");
}

// A plate with fourteen holes. Two that meet make it invalid, wherever they are among the others.
static void many_holes(const Kernel &k) {
    g_test = "many holes";
    const auto plate = [](const std::vector<std::pair<double, double>> &at) {
        Solid s = moved(PLATE, {}); // shares nothing with it
        for (const auto &[x, y] : at) {
            const Shell hole = cylinder({x, y, 0}, {0, 0, 2}, 1).pieces[0].outer;
            for (const auto &f : hole)
                f->bounds[0].orientation = false;
            hole[0]->same_sense = false;
            s.pieces[0].outer.push_back(hole[0]);
            s.pieces[0].outer[4]->bounds.push_back(hole[1]->bounds[0]); // top and bottom
            s.pieces[0].outer[5]->bounds.push_back(hole[2]->bounds[0]);
        }
        return s;
    };
    std::vector<std::pair<double, double>> at;
    for (int i = 0; i < 14; ++i)
        at.emplace_back(4 + 5 * (i % 7), 5 + 10 * (i / 7));
    const auto doubt = [&](const Solid &s) {
        const auto t = k.take_in(s, 1e-6);
        if (!t)
            return "not taken in: " + t.error().detail;
        const auto f = k.finish(*t);
        return f ? f->doubt : f.error().detail;
    };
    check(doubt(plate(at)).empty(), "a valid plate refused: " + doubt(plate(at)));
    for (const auto &[i, j] : {std::pair{0, 1}, {0, 13}, {7, 8}, {9, 12}}) {
        auto other = at;
        other[j] = {at[i].first + 1.2, at[i].second + 0.3};
        check(doubt(plate(other)) == "the result is not a valid shape",
              doubt(plate(other)) + ", holes " + std::to_string(i) + " and " + std::to_string(j) + " that meet");
    }
}

// A ring less a ball. Joining the faces of the right result leaves OCCT 8.0.1 a solid without a face, and that is
// "valid" as well.
static void spoilt_by_joining(const Kernel &k) {
    g_test = "spoilt by joining";
    const Solid ring = torus({0, 0, 0}, 0.335837054, 0.0552692343),
                ball = sphere({0.629140683, 0.317978073, -0.602063856}, 0.650926142);
    const SeriesResult raw = cut_all(ring, {ball}, options(1e-5, Check::None)),
                       r = cut_all(ring, {ball}, options(1e-5));
    check(r.way == Way::Exact && raw.way == Way::Exact, r.not_exact.detail);
    check(r.kept_split, "joined all the same");
    near(r.volume, *k.volume(*k.take_in(raw.solid, 1e-5)), 1e-5, "volume");
    near(double(faces(r.solid)), double(faces(raw.solid)), 0, "faces");
    check(r.volume > 0 && faces(r.solid) == 2, "the solid is there");
    // The pair cut goes the same way.
    CutOptions o;
    o.tolerance = 1e-5;
    const CutResult pair = cut(Op::Difference, ring, ball, o);
    check(pair.way == CutResult::Way::Exact, pair.not_exact.detail);
    near(pair.volume, r.volume, 1e-5, "volume of the pair cut");
}

// A kernel that loses one piece of a tool of two: its own check is OCCT's on what was cut, so only the volumes of
// the operands and the meshes can tell, and the first can't.
static void one_of_two(const Kernel &k) {
    g_test = "one of two pieces";
    // The kernel's own check, on tools that OCCT doesn't lose, finds nothing.
    const Solid two = together({drill(10, 10), drill(20, 10)});
    Counting c(k);
    SeriesResult r = cut_all(&c, PLATE, {two}, options());
    check(r.way == Way::Exact && c.cuts == 1 && r.pieces == 2, r.not_exact.detail);
    near(r.volume, 2400 - 4 * PI, 1e-9, "volume");
    c.instead = [](const Counting &me, const Shape &a, const std::vector<Shape> &tools, double t, bool check_it) {
        return me.cut_as_it_is(a, {tools.front()}, t, check_it);
    };
    check(cut_all(&c, PLATE, {two}, options()).checked == Check::Usual, "the neutral part can't see it");
    r = cut_all(&c, PLATE, {two}, options(0, Check::Full));
    check(r.way == Way::Mesh && r.not_exact.detail.find("the meshes lose") != std::string::npos, r.not_exact.detail);
    near(r.volume, 2400 - 4 * PI, 1e-3, "volume by mesh");
    // More taken than the tools have, and more left than there was.
    for (const auto &wrong : {std::vector<Solid>{drill(10, 10), drill(20, 10), box({30, 5, -1}, {5, 5, 4})}, {}}) {
        c.instead = [&](const Counting &me, const Shape &a, const std::vector<Shape> &, double t, bool) {
            std::vector<Shape> other;
            for (const Solid &s : wrong)
                other.push_back(*me.take_in(s, t));
            if (other.empty())
                return Outcome<Checked>(Checked{*me.take_in(box({0, 0, 0}, {40, 30, 3}), t), {}});
            return me.cut_as_it_is(a, other, t, true);
        };
        r = cut_all(&c, PLATE, {two}, options());
        check(r.way == Way::Mesh && r.not_exact.code == Code::CheckFailed, "an impossible volume was believed");
        check(r.operations == 1 && r.pieces == 2 && r.meshes == 3, "counts after an alarm");
    }
    // A kernel that can't cut a series at all.
    c.instead = [](const Counting &, const Shape &, const std::vector<Shape> &, double, bool) {
        return Outcome<Checked>(Error{Code::NotAvailable, "no"});
    };
    r = cut_all(&c, PLATE, {two}, options());
    check(r.way == Way::Mesh && r.not_exact.code == Code::NotAvailable, "no way by mesh");
}

static void cavities(const Kernel &k) {
    g_test = "cavities";
    const Solid block = box({0, 0, 0}, {10, 10, 10});
    const double ball = 4 * PI / 3;
    SeriesResult r = cut_all(&k, block, {sphere({3, 3, 3}, 1), sphere({7, 7, 7}, 1)}, options());
    check(r.way == Way::Exact && r.operations == 1, r.not_exact.detail);
    near(r.volume, 1000 - 2 * ball, 1e-9, "two hollows made");
    check(r.solid.pieces.size() == 1 && r.solid.pieces[0].cavities.size() == 2, "two hollows");
    // A tool wholly in the hollow has nothing to take; one that is larger than it takes the rest.
    const Solid hollow = with_round_cavity(block, {5, 5, 5}, 2);
    r = cut_all(&k, hollow, {sphere({5, 5, 5}, 1)}, options());
    check(r.way == Way::Exact, "within the hollow: " + r.not_exact.detail);
    near(r.volume, 1000 - 8 * ball, 1e-9, "within the hollow");
    r = cut_all(&k, hollow, {sphere({5, 5, 5}, 3)}, options());
    check(r.way == Way::Exact, "around the hollow: " + r.not_exact.detail);
    near(r.volume, 1000 - 27 * ball, 1e-9, "around the hollow");
    // All of it.
    r = cut_all(&k, block, {box({-1, -1, -1}, {6, 12, 12}), box({4, -1, -1}, {9, 12, 12}), sphere({5, 5, 5}, 1)},
                options());
    check(r.way == Way::Exact && r.nothing_left && r.volume == 0 && r.solid.pieces.empty(),
          "nothing left: " + r.not_exact.detail);
}

// Tools that touch the solid and take nothing, or share a face with it: right results, and no alarm.
static void touching(const Kernel &k) {
    const Solid block = box({0, 0, 0}, {10, 10, 10}), rod = cylinder({0, 0, 0}, {0, 0, 10}, 3);
    const struct {
        const char *name;
        Solid solid, tool;
        double volume;
    } cases[] = {
        {"a box on a face", block, box({2, 2, 10}, {3, 3, 3}), 1000},
        {"a box of the same size beside it", block, box({10, 0, 0}, {10, 10, 10}), 1000},
        {"a box at an edge", block, box({10, 10, 0}, {5, 5, 10}), 1000},
        {"a box at a corner", block, box({10, 10, 10}, {5, 5, 5}), 1000},
        {"a cylinder that touches a face", block, cylinder({5, -2, 13}, {0, 14, 0}, 3), 1000},
        {"a ball that touches a face", block, sphere({5, 5, 12}, 2), 1000},
        {"a cylinder inside that touches a face", block, cylinder({5, -2, 7}, {0, 14, 0}, 3), 1000 - 90 * PI},
        {"a slot level with the top", block, box({3, -1, 5}, {4, 12, 5}), 800},
        {"a slot level with three faces", block, box({6, 0, 5}, {4, 10, 5}), 800},
        {"half of it", block, box({5, 0, 0}, {5, 10, 10}), 500},
        {"a rod beside a rod", rod, cylinder({6, 0, 0}, {0, 0, 10}, 3), 90 * PI},
        {"a rod's own end", rod, cylinder({0, 0, 5}, {0, 0, 5}, 3), 45 * PI},
        {"a tube around a rod", rod, tube({0, 0, 0}, {0, 0, 10}, 4, 3), 90 * PI},
        {"a rod in its tube", tube({0, 0, 0}, {0, 0, 10}, 4, 3), rod, 70 * PI},
    };
    for (const Check level : {Check::Usual, Check::Full})
        for (const auto &c : cases) {
            g_test = std::string("touching, ") + c.name;
            const SeriesResult r = cut_all(&k, c.solid, {c.tool}, options(0, level));
            check(r.way == Way::Exact, "an alarm: " + r.not_exact.detail);
            near(r.volume, c.volume, 1e-6, "volume");
            check(r.checked == level || !r.unchecked.empty(), "the level isn't told");
        }
}

// Two edges that should meet and don't, by less than the tolerance: the mesh has a gap there and can't tell anything.
static void mesh_with_a_gap(const Kernel &k) {
    g_test = "a mesh with a gap";
    Solid s = box({0, 0, 0}, {10, 10, 10});
    for (OrientedEdgeN &e : s.pieces[0].outer[4]->bounds[0].loop->edges)
        for (Vec3 *p : {&e.start, &e.end, &e.e_start, &e.e_end})
            p->z += 0.01;
    const SeriesResult r = cut_all(&k, s, {cylinder({5, 5, -1}, {0, 0, 12}, 2)}, options(0.05, Check::Full));
    check(r.way == Way::Exact, r.not_exact.detail);
    near(r.volume, 1000 - 40 * PI, 2e-3, "volume");
    check(r.checked == Check::Usual, "said to be checked by a mesh with a gap");
    check(r.unchecked.rfind("not checked by mesh", 0) == 0, "not said why: " + r.unchecked);
}

// Far from the origin: the same cuts, and what they don't touch comes back with the numbers it came with.
static void far_away(const Kernel &k) {
    // Two overlapping holes in a plate. OCCT 8.0.2, given these where they are, leaves one of them out in half of the
    // places at a distance of a hundred times the plate's size.
    for (const double away : {0.0, 1e4, 1e6, -3e6, 1e7}) {
        g_test = "far away, at " + std::to_string(away);
        for (const Check level : {Check::None, Check::Usual, Check::Full})
            for (int i = 1; i < 60; i += level == Check::Usual ? 4 : 13) {
                const Vec3 o{away + 13.7 * i, 0.7 * away + 3.1 * i, -0.3 * away};
                const double r = 500, d = 100 + 13.0 * i;
                const double lens = 2 * r * r * std::acos(d / 2 / r) - d / 2 * std::sqrt(4 * r * r - d * d);
                const Solid plate = box(o, {1e4, 1e4, 1e3});
                const std::vector<Solid> tools = {cylinder(o + Vec3{5000, 5000, -1000}, {0, 0, 3000}, r),
                                                  cylinder(o + Vec3{5000 + d, 5000, -1000}, {0, 0, 3000}, r)};
                const SeriesResult s = cut_all(&k, plate, tools, options(0, level));
                check(s.way == Way::Exact && s.retries == 0, "an alarm: " + s.not_exact.detail);
                if (s.way != Way::Exact)
                    continue;
                near(*k.volume(*k.take_in(moved(s.solid, o * -1.0), 1e-2)), 1e11 - (2 * PI * r * r - lens) * 1000, 1e-6,
                     "volume");
                size_t corners = 0;
                for_each_face(plate, [&](const auto &f) {
                    const Vec3 p = f->bounds[0].loop->edges[0].start;
                    bool found = false;
                    for_each_face(s.solid, [&](const auto &g) {
                        for (const FaceBoundN &b : g->bounds)
                            for (const OrientedEdgeN &e : b.loop->edges)
                                found = found || (e.start.x == p.x && e.start.y == p.y && e.start.z == p.z);
                    });
                    corners += found;
                });
                check(corners == 6, "a corner's numbers have changed");
            }
        // The pair cut, and a kernel that is not OCCT, which gives back what it was given.
        const Vec3 o{away + 0.1, 0.7 * away + 0.2, 0.3};
        CutOptions c;
        const CutResult pair = cut(&k, Op::Difference, box(o, {1, 1, 1}), box(o + Vec3{0.5, -1, -1}, {3, 3, 3}), c);
        check(pair.way == CutResult::Way::Exact, pair.not_exact.detail);
        near(pair.volume, 0.5, 1e-6 + 1e-15 * std::abs(away), "volume of a pair");
        Counting same(k);
        std::vector<Vec3> seen;
        same.instead = [&](const Counting &me, const Shape &a, const std::vector<Shape> &tools, double t,
                           bool check_it) {
            seen.push_back((*me.give_back(a)).pieces[0].outer[0]->bounds[0].loop->edges[0].start);
            return me.cut_as_it_is(a, tools, t, check_it);
        };
        cut_all(&same, box(o, {1, 1, 1}), {box(o + Vec3{0.5, -1, -1}, {3, 3, 3})}, options());
        check(seen.size() == 1 && std::abs(seen[0].x) < 3 && std::abs(seen[0].y) < 3, "not cut near the origin");
    }
}

static void bad_input(const Kernel *k) {
    g_test = "bad input";
    const auto refused = [&](const SeriesResult &r, const char *what) {
        check(r.way == Way::None && r.failure.code == Code::BadInput && !r.nothing_left, what);
    };
    refused(cut_all(k, Solid{}, {PLATE}, options()), "no solid");
    refused(cut_all(k, PLATE, {Solid{}}, options()), "an empty tool");
    refused(cut_all(k, PLATE, {drill(5, 5)}, options(-1)), "a negative tolerance");
    refused(cut_all(k, PLATE, {drill(5, 5)}, options(std::nan(""))), "no number as tolerance");
    const SeriesResult r = cut_all(k, PLATE, {}, options());
    check(r.way == Way::Exact && r.pieces == 0 && faces(r.solid) == 6, "no tools");
}

// The box around a solid holds all of its mesh, and isn't far larger.
static void boxes() {
    g_test = "boxes";
    const Solid solids[] = {PLATE,
                            drill(3, 4),
                            round({1, 2, 3}, {3, 4, 5}, 2, 1),
                            round({1, 2, 3}, {3, 4, 5}, 2, 2),
                            sphere({5, 6, 7}, 3),
                            torus({1, 2, 3}, 5, 1),
                            pillow({4, 5, 6}, 1),
                            tube({0, 0, 0}, {1, 2, 3}, 3, 2)};
    for (const Solid &s : solids) {
        const Box b = box_of(s);
        const SeriesResult m = cut_all(nullptr, s, {box(b.low - Vec3{1, 1, 1}, {1.0001, 1.0001, 1.0001})}, options());
        check(m.way != Way::None, m.failure.detail);
        Box mesh;
        for (size_t i = 0; i + 2 < m.mesh.positions.size(); i += 3)
            mesh.add(m.mesh_origin + Vec3{m.mesh.positions[i], m.mesh.positions[i + 1], m.mesh.positions[i + 2]});
        const double slack = 1e-3;
        check(m.way == Way::Exact ||
                  (mesh.low.x > b.low.x - slack && mesh.low.y > b.low.y - slack && mesh.low.z > b.low.z - slack &&
                   mesh.high.x < b.high.x + slack && mesh.high.y < b.high.y + slack && mesh.high.z < b.high.z + slack),
              "smaller than the solid");
        check(m.way == Way::Exact || b.size() < 1.2 * mesh.size(), "far larger than the solid");
    }
    Solid tip = one({round({0, 0, 0}, {0, 0, 1}, 2, 1).pieces[0].outer[0]});
    tip.pieces[0].outer[0]->bounds[0].loop->edges.resize(1); // a circle only: the face goes on to the tip at z = 2
    check(box_of(tip).high.z >= 2 - 1e-9, "a cone's tip left out");
    check(box_of(moved(PLATE, {100, 0, 0})).apart(box_of(PLATE), 59.9), "apart");
    check(!box_of(moved(PLATE, {100, 0, 0})).apart(box_of(PLATE), 60.1), "not apart");
}

int main() {
    const Kernel *exact = exact_kernel();
    out_of_reach(exact);
    overlooked_ball();
    bad_input(exact);
    boxes();
    if (exact) {
        faces_left_inside(*exact);
        two_tries(*exact);
        many_holes(*exact);
        grooves(*exact);
        spoilt_by_joining(*exact);
        one_of_two(*exact);
        cavities(*exact);
        far_away(*exact);
        touching(*exact);
        mesh_with_a_gap(*exact);
        counts(*exact);
        levels(*exact);
        another_order(*exact);
    }
    std::printf("series (%s): %s\n", exact ? exact->name() : "none", g_fail ? "FAILED" : "all passed");
    return g_fail != 0;
}
