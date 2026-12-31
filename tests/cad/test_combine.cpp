// One operation on two shapes that a kernel holds, and cuts one after another (src/kernel/combine.h). Built with the
// exact kernel of the native module and with none; run by tests/cad/run.sh.
#include <cmath>
#include <cstdio>
#include <functional>
#include <limits>
#include <string>

#include "../../src/kernel/combine.h"
#include "kernel_solids.h"

using namespace solids;
using namespace adacpp::kernel;
using Code = Error::Code;
using Level = Report::Checked;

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
static bool has(const std::string &text, const std::string &part) {
    return text.find(part) != std::string::npos;
}
static Shape taken(const Kernel &k, const Solid &s) {
    return *k.take_in(s, 1e-7);
}

// Another kernel with its operations counted, and spoilt where that is wanted.
struct Spoilt : Kernel {
    const Kernel &k;
    mutable size_t operations = 0, copies = 0, close = 0;
    std::function<Outcome<Combined>(Op, const Shape &, const Shape &, const CombineOptions &)> instead;
    double volumes_off = 0;                   // what `volume` is off by, as a part of it, and `close_volume` isn't
    bool only_roughly = false;                // `close_volume` gives none
    std::function<Outcome<Apart>()> apart_is; // in place of what the kernel finds

    explicit Spoilt(const Kernel &other) : k(other) {}
    const char *name() const override {
        return "spoilt";
    }
    Outcome<Combined> as_it_is(Op op, const Shape &a, const Shape &b, const CombineOptions &o) const {
        const auto r = k.combine(op, open<Shape>(a), open<Shape>(b), o);
        return r ? Outcome<Combined>(Combined{wrap(r->shape), r->gave_up, r->doubt, r->unchecked}) : r.error();
    }

private:
    Outcome<Shape> do_take_in(const Solid &s, double tolerance) const override {
        return passed(k.take_in(s, tolerance));
    }
    Outcome<double> do_volume(const Shape &s) const override {
        const auto v = k.volume(open<Shape>(s));
        return v ? Outcome<double>(*v * (1 + volumes_off)) : v;
    }
    Outcome<double> do_close_volume(const Shape &s) const override {
        ++close;
        if (only_roughly)
            return Error{Code::Failed, "too long"};
        return k.close_volume(open<Shape>(s));
    }
    Outcome<Shape> do_as_solids(const Shape &s) const override {
        return passed(k.as_solids(open<Shape>(s)));
    }
    Outcome<Apart> do_apart(const Shape &s) const override {
        return apart_is ? apart_is() : k.apart(open<Shape>(s));
    }
    Outcome<Combined> do_combine(Op op, const Shape &a, const Shape &b, const CombineOptions &o) const override {
        ++operations;
        copies += o.keep_operands;
        return instead && !o.keep_operands ? instead(op, a, b, o) : as_it_is(op, a, b, o);
    }
    Outcome<std::vector<Shape>> do_tool_faces(const Shape &s) const override {
        const auto r = k.tool_faces(open<Shape>(s));
        if (!r)
            return r.error();
        std::vector<Shape> out;
        for (const Shape &f : *r)
            out.push_back(wrap(f));
        return out;
    }
    Outcome<Shape> passed(const Outcome<Shape> &r) const {
        return r ? Outcome<Shape>(wrap(*r)) : r.error();
    }
};

// Only what `cut_all` needs of a kernel, and nothing of this.
struct Lacking : Kernel {
    const char *name() const override {
        return "lacking";
    }

private:
    Outcome<Shape> do_take_in(const Solid &, double) const override {
        return wrap(0);
    }
};

// As far as `combine` goes, and with nothing to check by.
struct Unchecking : Lacking {
private:
    Outcome<Combined> do_combine(Op, const Shape &a, const Shape &, const CombineOptions &) const override {
        return Combined{a, false, {}, {}};
    }
};

static const Solid PLATE = box({0, 0, 0}, {40, 30, 2});
static Solid drill(double x, double y, double r = 1) {
    return cylinder({x, y, -1}, {0, 0, 4}, r);
}

static void three_kinds(const Kernel &k) {
    g_test = "three kinds";
    const double hole = 2 * PI, pin = 4 * PI;
    const struct {
        Op op;
        double volume;
        Level level;
    } all[] = {{Op::Difference, 2400 - hole, Level::Usual},
               {Op::Union, 2400 + pin - hole, Level::Bounds},
               {Op::Intersection, hole, Level::Bounds}};
    for (const auto &[op, volume, level] : all)
        for (const bool compare : {false, true}) {
            const Spoilt c(k);
            const auto r = combine(c, op, taken(c, PLATE), taken(c, drill(10, 10)), compare);
            check(bool(r) && !r->gave_up, "no result");
            if (!r)
                continue;
            near(*c.volume(r->shape), volume, 1e-9, "volume");
            check(r->report.doubt.empty() && r->report.unchecked.empty(), r->report.doubt + r->report.unchecked);
            check(r->report.checked == (compare ? Level::Full : level), "level");
            check(c.operations == (compare ? 2u : 1u) && c.copies == (compare ? 1u : 0u), "operations");
            check(c.close == 0, "volumes measured closely without a need");
        }
}

// What a kernel gives in place of the right result comes back, with what is wrong with it.
static void wrong_results(const Kernel &k) {
    g_test = "wrong results";
    Spoilt c(k);
    const Shape plate = taken(c, PLATE), tool = taken(c, drill(10, 10)), small = taken(c, drill(10, 10, 0.5));
    const auto giving = [&](const Shape &shape) {
        c.instead = [&c, shape](Op, const Shape &, const Shape &, const CombineOptions &) {
            return Combined{*c.as_solids(shape), false, {}, {}};
        };
    };
    const auto expect = [&](Op op, bool compare, const std::string &doubt, const std::string &what) {
        const auto r = combine(c, op, plate, tool, compare);
        check(bool(r), what + ": no result");
        check(r && (doubt.empty() ? r->report.doubt.empty() : has(r->report.doubt, doubt)),
              what + ": " + (r ? r->report.doubt : ""));
        return r;
    };
    giving(tool);
    const auto r = expect(Op::Union, false, "its volume is 12.5664", "a union without the larger one");
    near(*c.volume(r->shape), 4 * PI, 1e-9, "the volume of what came back");
    check(c.close > 0, "refused without a close look");
    expect(Op::Difference, false, "allow 2387.43 to 2400", "a difference that is the tool");
    giving(plate);
    expect(Op::Intersection, false, "its volume is 2400", "an intersection that is the larger one");
    // Within the bounds, and so found only by comparing.
    expect(Op::Union, false, "", "a union without the smaller one");
    expect(Op::Union, true, "don't add up", "a union without the smaller one, compared");
    giving(small);
    expect(Op::Intersection, false, "", "a part of the intersection");
    expect(Op::Intersection, true, "don't add up", "a part of the intersection, compared");

    c.instead = [&c](Op op, const Shape &a, const Shape &b, const CombineOptions &o) -> Outcome<Combined> {
        auto done = *c.as_it_is(op, a, b, o);
        done.doubt = "a face is missing";
        return done;
    };
    const auto told = combine(c, Op::Difference, plate, tool);
    check(told && told->report.doubt == "a face is missing" && told->report.checked == Level::Usual, "the kernel's");
    c.instead = [](Op, const Shape &, const Shape &, const CombineOptions &) -> Outcome<Combined> {
        return Error{Code::Failed, "no luck"};
    };
    const auto none = combine(c, Op::Difference, plate, tool);
    check(!none && none.error().detail == "no luck", "a failure");
}

// Volumes that are a little off don't refuse a right result. Where they can't be known better, the doubt says so.
static void no_false_refusal(const Kernel &k) {
    g_test = "no false refusal";
    Spoilt c(k);
    c.volumes_off = 0.01;
    const auto fine = combine(c, Op::Difference, taken(c, PLATE), taken(c, drill(10, 10)), true);
    check(fine && fine->report.doubt.empty() && fine->report.checked == Level::Full, "volumes that are off");
    c.only_roughly = true;
    c.volumes_off = 0;
    c.instead = [&](Op, const Shape &, const Shape &b, const CombineOptions &) { return Combined{b, false, {}, {}}; };
    const auto rough = combine(c, Op::Union, taken(c, PLATE), taken(c, drill(10, 10)));
    check(rough && has(rough->report.doubt, "its volume is") && has(rough->report.doubt, "known only roughly"),
          "volumes that are known roughly");
}

// The close measure of a volume: right where the quick one is off, and with an end.
static void close_volumes(const Kernel &k) {
    g_test = "close volumes";
    // A quarter of a cylinder, its round side a rational spline.
    const double r = 2, h = 3;
    const Vec3 o{0, 0, 0}, x{r, 0, 0}, y{0, r, 0}, up{0, 0, h};
    const auto arc = [&](const Vec3 &at) {
        return std::make_shared<CircleCurve>(Frame::from_axis_ref(at, {0, 0, 1}, {1, 0, 0}), r);
    };
    const auto side = std::make_shared<BSplineSurface>();
    side->u_degree = 2;
    side->v_degree = 1;
    side->nu = 3;
    side->nv = 2;
    side->Uu = {0, 0, 0, 1, 1, 1};
    side->Uv = {0, 0, 1, 1};
    const double w = std::sqrt(0.5);
    side->ctrl = {x, x + up, x + y, x + y + up, y, y + up};
    side->weights = {1, 1, w, w, 1, 1};
    const auto cap = [&](const Vec3 &at, double way) {
        return std::make_shared<PlaneSurface>(Frame::from_axis_ref(at, {0, 0, way}, {1, 0, 0}));
    };
    const Solid quarter = one(
        {face(side,
              {bound({edge(x, y, arc(o)), edge(y, y + up), edge(y + up, x + up, arc(up), false), edge(x + up, x)})}),
         face(cap(o, -1), {bound({edge(o, y), edge(y, x, arc(o), false), edge(x, o)})}),
         face(cap(up, 1), {bound({edge(up, x + up), edge(x + up, y + up, arc(up)), edge(y + up, up)})}),
         flat({o, x, x + up, up}), flat({y, o, up, y + up})});
    const auto v = k.close_volume(taken(k, quarter));
    check(bool(v), v ? "" : v.error().detail);
    near(v ? *v : 0, PI * r * r * h / 4, 1e-9, "a rational side");
    near(*k.close_volume(taken(k, pillow({4, 4, 2}, 1))), 36, 1e-9, "a spline without weights");

    // Cylinders that meet at an angle, at this size: an integration by steps to a part of the volume went on and on.
    constexpr double S = 20000;
    const struct {
        double height, radius;
        Vec3 at, along;
    } pairs[] = {{0.5, 0.8, {1, 0.3, 0.8}, {0.8, 0.5, -0.3}},
                 {0.8, 0.1, {0.8, 0.4, 0.1}, {-0.6, 2, 2.2}},
                 {1.2, 0.7, {0, 0.7, 0.8}, {0.2, -2.9, -0.6}},
                 {1.8, 0.5, {-1, -0.5, 1}, {-1.7, -0.5, -1.5}},
                 {2, 0.6, {0.6, -0.5, -0.1}, {1, -1, 0.6}}};
    for (const auto &p : pairs) {
        const Shape a = *k.take_in(cylinder({0, 0, 0}, {0, 0, p.height * S}, 0.8 * S), 1e-6 * S);
        const Shape b = *k.take_in(cylinder(p.at * S, p.along * S, p.radius * S), 1e-6 * S);
        double sum = 0;
        for (const Op op : {Op::Difference, Op::Intersection}) {
            const auto made = k.combine(op, a, b, {});
            const auto close = k.close_volume(made->shape);
            check(bool(close), close ? "" : close.error().detail);
            sum += close ? *close : 0;
        }
        near(sum, *k.volume(a), 1e-6, "the parts of a large cylinder");
    }
}

// A doubt about volumes says nothing when the solids of one operand overlap. When that isn't known, it stays.
static void solids_of_one_operand(const Kernel &k) {
    g_test = "solids of one operand";
    Spoilt c(k);
    const std::string wrong = "its volume is", maybe = "too many close to each other";
    const auto spoilt = [&](const Shape &operand, const Shape &given) {
        c.instead = [&c, given](Op, const Shape &, const Shape &, const CombineOptions &) {
            return Combined{*c.as_solids(given), false, {}, {}};
        };
        const auto r = combine(c, Op::Union, operand, taken(c, drill(300, 10)));
        check(bool(r), "no result");
        return r ? r->report : Report{};
    };
    const Shape plate = taken(c, PLATE), aside = taken(c, drill(100, 10));
    Report r;
    c.apart_is = [] { return Apart::No; };
    r = spoilt(plate, aside);
    check(r.doubt.empty() && r.checked == Level::None && has(r.unchecked, "overlap"), "found: " + r.doubt);
    c.apart_is = [] { return Apart::Unknown; };
    r = spoilt(plate, aside);
    check(has(r.doubt, wrong) && has(r.doubt, maybe) && r.checked == Level::Bounds, "not known: " + r.doubt);
    c.apart_is = [] { return Error{Code::Failed, "no luck"}; };
    r = spoilt(plate, aside);
    check(has(r.doubt, wrong) && !has(r.doubt, maybe) && r.checked == Level::Bounds, "an error: " + r.doubt);

    // As the kernel itself finds it.
    c.apart_is = nullptr;
    const auto row = [&](int count, double length) {
        Solid s;
        for (int i = 0; i < count; ++i)
            s.pieces.push_back(box({2.0 * i, 0, 0}, {length, 1, 1}).pieces[0]);
        return taken(c, s);
    };
    r = spoilt(row(20, 2), aside);
    check(has(r.doubt, wrong) && !has(r.doubt, maybe), "20 that touch: " + r.doubt);
    r = spoilt(row(20, 2.5), aside);
    check(r.doubt.empty() && has(r.unchecked, "overlap"), "20 that overlap: " + r.doubt);
    r = spoilt(row(60, 2), aside);
    check(has(r.doubt, wrong) && has(r.doubt, maybe), "60 that touch: " + r.doubt);
    c.instead = nullptr;
    const auto right = combine(c, Op::Union, row(60, 2), taken(c, drill(300, 10)));
    check(right && right->report.doubt.empty() && right->report.checked == Level::Bounds, "60 that touch, not spoilt");
}

// Shapes that aren't closed solids go through as they are.
static void not_solids(const Kernel &k) {
    g_test = "not solids";
    const Shape plate = taken(k, PLATE), tool = taken(k, drill(10, 10));
    const auto faces = cut_in_turn(k, plate, {tool});
    check(faces && faces->tool_faces.size() == 1, "the wall of a hole");
    if (!faces || faces->tool_faces.empty())
        return;
    const Shape wall = faces->tool_faces[0];
    for (const bool compare : {false, true}) {
        const auto r = combine(k, Op::Intersection, wall, plate, compare);
        check(r && r->report.checked == Level::None && has(r->report.unchecked, "not a solid") &&
                  r->report.doubt.empty(),
              "a face");
    }
    const auto nothing = combine(k, Op::Difference, plate, wall);
    check(nothing && nothing->gave_up && nothing->report.checked == Level::None, "a solid less a face");
    const auto cut = cut_in_turn(k, plate, {tool, wall});
    check(!cut && cut.error().code == Code::BadInput && has(cut.error().detail, "tool 1"), "a face as a tool");
    const auto beside = combine(k, Op::Intersection, plate, taken(k, drill(100, 10)));
    check(beside && beside->report.doubt.empty() && *k.volume(beside->shape) == 0, "nothing in common");
    // What is nothing can go on: it is no solid any more.
    const auto on = combine(k, Op::Union, beside->shape, plate);
    check(on && on->report.checked == Level::None && !on->report.unchecked.empty(), "a result that is empty");
}

static void in_turn(const Kernel &k) {
    g_test = "in turn";
    const Spoilt c(k);
    std::vector<Shape> tools;
    for (const Solid &s : {drill(10, 10), box({10, 10, -1}, {5, 5, 4}), drill(30, 10), drill(100, 10)})
        tools.push_back(taken(c, s));
    const auto r = cut_in_turn(c, taken(c, PLATE), tools);
    check(bool(r), "no result");
    if (!r)
        return;
    near(*c.volume(r->shape), 2400 - 50 - 1.5 * PI - 2 * PI, 1e-9, "volume");
    // The first hole's wall, the box's four sides, the other hole's wall; nothing of the one beside the plate.
    near(double(r->tool_faces.size()), 6, 0, "faces of the tools");
    check(r->reports.size() == 4 && c.operations == 4, "one operation and one report for each tool");
    for (const Report &one : r->reports)
        check(one.checked == Level::Usual && one.doubt.empty(), "a cut: " + one.doubt + one.unchecked);
    const auto none = cut_in_turn(c, taken(c, PLATE), {});
    check(none && none->tool_faces.empty() && none->reports.empty(), "no tools");
    check(!c.tool_faces(taken(c, PLATE)), "faces of what wasn't cut");
}

static void lacking() {
    g_test = "lacking";
    const Lacking k;
    const Shape s = *k.take_in({}, 1);
    const auto r = combine(k, Op::Union, s, s);
    check(!r && r.error().code == Code::NotAvailable && r.error().detail == "lacking can't combine shapes", "combine");
    const auto cut = cut_in_turn(k, s, {s});
    check(!cut && cut.error().code == Code::NotAvailable, "cuts in turn");
    const Unchecking u;
    const Shape t = *u.take_in({}, 1);
    const auto done = combine(u, Op::Union, t, t, true);
    check(done && done->report.checked == Level::None &&
              has(done->report.unchecked, "can't tell whether a shape is a closed solid"),
          "a result without a check");
    check(!combine(u, Op::Union, s, t) && combine(u, Op::Union, s, t).error().code == Code::ForeignShape, "foreign");
}

int main() {
    const Kernel *exact = exact_kernel();
    lacking();
    if (exact) {
        three_kinds(*exact);
        wrong_results(*exact);
        no_false_refusal(*exact);
        close_volumes(*exact);
        solids_of_one_operand(*exact);
        not_solids(*exact);
        in_turn(*exact);
    }
    std::printf("combine (%s): %s\n", exact ? exact->name() : "none", g_fail ? "FAILED" : "all passed");
    return g_fail != 0;
}
