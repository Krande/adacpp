#include "occt_kernel.h"

#include <algorithm>
#include <cmath>
#include <limits>

#include <BOPAlgo_PaveFiller.hxx>
#include <BRepAlgoAPI_Common.hxx>
#include <BRepAlgoAPI_Cut.hxx>
#include <BRepAlgoAPI_Fuse.hxx>
#include <BRepBuilderAPI_Copy.hxx>
#include <NCollection_List.hxx>
#include <Precision.hxx>
#include <ShapeUpgrade_UnifySameDomain.hxx>
#include <TopExp_Explorer.hxx>
#include <TopoDS.hxx>

#include "../../occt_compat.h"
#include "check_cut.h"
#include "convert.h"

namespace adacpp::kernel {

namespace occt {

namespace {

template <class T, class F> Outcome<T> inside(F &&f) {
    try {
        return f();
    } catch (const Refusal &r) {
        return r.error;
    } catch (const Standard_Failure &e) {
        return Error{Error::Code::Failed, std::string(occt_failure_type(e)) + " " + occt_failure_message(e)};
    }
}

// Nothing where the tool fails.
TopoDS_Shape joined(const TopoDS_Shape &raw) {
    try {
        // On a copy: the tool changes the shape it is given, the volume of its faces too.
        ShapeUpgrade_UnifySameDomain unify(BRepBuilderAPI_Copy(raw, true, false).Shape(), true, true, false);
        unify.Build();
        return unify.Shape();
    } catch (const Standard_Failure &) {
        return {};
    }
}

bool has_solid(const TopoDS_Shape &s) {
    return !s.IsNull() && TopExp_Explorer(s, TopAbs_SOLID).More();
}

size_t count(const TopoDS_Shape &s) {
    size_t n = 0;
    for (const TopAbs_ShapeEnum kind : {TopAbs_FACE, TopAbs_EDGE})
        for (TopExp_Explorer x(s, kind); x.More(); x.Next())
            ++n;
    return n;
}

// Faces that one surface was split into joined again, and the whole found valid. `raw` stays as it is, and is what
// comes back where there was nothing to join, or the joined one isn't valid or has another volume: the tool can turn
// a solid inside out or leave one without a face, which still is a valid shape.
struct Finished {
    Taken taken;
    bool kept_split = false;
};
Finished finished(const TopoDS_Shape &raw, double volume) {
    constexpr double SAME = 1e-5;
    if (!has_solid(raw))
        return {};
    const TopoDS_Shape s = joined(raw);
    const bool any = s.IsNull() || count(s) != count(raw);
    if (std::isnan(volume))
        volume = volume_of(raw);
    if (!any && valid(raw))
        return {{raw, volume, nullptr}};
    if (has_solid(s)) // where nothing was joined too: the tool mends some shapes on its way
        if (const double v = volume_of(s); std::abs(v - volume) <= SAME * volume && valid(s))
            return {{s, v, nullptr}};
    if (any && valid(raw))
        return {{raw, volume, nullptr}, true};
    throw Refusal{{Error::Code::Failed, "the result is not a valid shape"}};
}

class OcctKernel final : public Kernel {
public:
    const char *name() const override {
        return "OCCT";
    }

private:
    Outcome<Shape> do_take_in(const Solid &s, double tolerance) const override {
        return inside<Shape>([&] { return wrap(to_occt(s, tolerance)); });
    }
    Outcome<Solid> do_give_back(const Shape &s) const override {
        return inside<Solid>([&] { return from_occt(open<Taken>(s).shape); });
    }
    Outcome<double> do_volume(const Shape &s) const override {
        const Taken &t = open<Taken>(s);
        return std::isnan(t.volume) ? volume_of(t.shape) : t.volume;
    }
    Outcome<Checked> do_subtract(const Shape &sa, const std::vector<Shape> &tools, double tolerance,
                                 bool check) const override {
        return inside<Checked>([&]() -> Outcome<Checked> {
            const Taken &a = open<Taken>(sa);
            NCollection_List<TopoDS_Shape> from, less;
            from.Append(a.shape);
            std::vector<TopoDS_Shape> pieces;
            for (const Shape &t : tools) {
                pieces.push_back(open<Taken>(t).shape);
                less.Append(pieces.back());
            }
            BRepAlgoAPI_Cut cut;
            cut.SetArguments(from);
            cut.SetTools(less);
            cut.SetNonDestructive(true);
            cut.SetRunParallel(false);
            cut.SetToFillHistory(false);
            if (tolerance > Precision::Confusion())
                cut.SetFuzzyValue(tolerance);
            cut.Build();
            if (!cut.IsDone() || cut.HasErrors())
                return Error{Error::Code::Failed, "the boolean reported errors"};
            const TopoDS_Shape result = has_solid(cut.Shape()) ? cut.Shape() : TopoDS_Shape();
            if (!check)
                return Checked{wrap(Taken{result, std::numeric_limits<double>::quiet_NaN(), nullptr}), {}};
            double smallest = std::isnan(a.volume) ? volume_of(a.shape) : a.volume;
            for (const Shape &t : tools)
                smallest = std::min(smallest, open<Taken>(t).volume);
            return Checked{wrap(measured(result, a)), doubt(cut, a.shape, pieces, tolerance, smallest)};
        });
    }
    Outcome<Checked> do_finish(const Shape &s) const override {
        return inside<Checked>([&]() -> Outcome<Checked> {
            const Taken &t = open<Taken>(s);
            if (t.shape.IsNull())
                return Checked{s, {}};
            try {
                Finished f = finished(t.shape, t.volume);
                return Checked{wrap(std::move(f.taken)), {}, f.kept_split};
            } catch (const Refusal &r) {
                return Checked{s, r.error.detail};
            }
        });
    }
    Outcome<std::vector<Shape>> do_boolean(const Shape &sa, const Shape &sb, const std::vector<Op> &ops,
                                           double tolerance) const override {
        return inside<std::vector<Shape>>([&]() -> Outcome<std::vector<Shape>> {
            const TopoDS_Shape &a = open<Taken>(sa).shape, &b = open<Taken>(sb).shape;
            NCollection_List<TopoDS_Shape> both;
            both.Append(a);
            both.Append(b);
            BOPAlgo_PaveFiller meet;
            meet.SetArguments(both);
            meet.SetNonDestructive(true);
            meet.SetRunParallel(false);
            if (tolerance > Precision::Confusion())
                meet.SetFuzzyValue(tolerance);
            meet.Perform();
            if (meet.HasErrors())
                return Error{Error::Code::Failed, "the solids' faces could not be intersected"};
            std::vector<Shape> out;
            const auto keep = [&](BRepAlgoAPI_BooleanOperation &&done) {
                if (!done.IsDone() || done.HasErrors())
                    throw Refusal{{Error::Code::Failed, "the boolean reported errors"}};
                out.push_back(wrap(finished(done.Shape(), std::numeric_limits<double>::quiet_NaN()).taken));
            };
            for (const Op op : ops) {
                if (op == Op::Union)
                    keep(BRepAlgoAPI_Fuse(a, b, meet));
                else if (op == Op::Intersection)
                    keep(BRepAlgoAPI_Common(a, b, meet));
                else
                    keep(BRepAlgoAPI_Cut(a, b, meet));
            }
            return out;
        });
    }
};

} // namespace
} // namespace occt

const Kernel &occt_kernel() {
    static const occt::OcctKernel kernel;
    return kernel;
}

} // namespace adacpp::kernel
