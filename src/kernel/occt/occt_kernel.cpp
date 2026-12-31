#include "occt_kernel.h"

#include <algorithm>
#include <cmath>
#include <limits>
#include <memory>
#include <new>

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
#include "handle.h"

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

std::unique_ptr<BRepAlgoAPI_BooleanOperation> done(Op op, const TopoDS_Shape &a, const TopoDS_Shape &b) {
    if (op == Op::Union)
        return std::make_unique<BRepAlgoAPI_Fuse>(a, b);
    if (op == Op::Intersection)
        return std::make_unique<BRepAlgoAPI_Common>(a, b);
    return std::make_unique<BRepAlgoAPI_Cut>(a, b);
}

// The faces of `cut` that come from the first solid of a series, by what was known of `before`.
OwnFaces own_faces(BRepAlgoAPI_BooleanOperation &cut, const Taken &before) {
    OwnFaces own, first;
    if (!before.own)
        for (TopExp_Explorer f(before.shape, TopAbs_FACE); f.More(); f.Next())
            first.Add(f.Current());
    for (const TopoDS_Shape &f : before.own ? *before.own : first) {
        const NCollection_List<TopoDS_Shape> &parts = cut.Modified(f);
        for (const TopoDS_Shape &part : parts)
            own.Add(part);
        if (parts.IsEmpty() && !cut.IsDeleted(f))
            own.Add(f);
    }
    return own;
}

class OcctKernel final : public Kernel {
public:
    const char *name() const override {
        return "OCCT";
    }
    Shape hold(const TopoDS_Shape &s) const {
        return wrap(Taken{s, std::numeric_limits<double>::quiet_NaN(), nullptr});
    }
    static const TopoDS_Shape &held(const Shape &s) {
        return open<Taken>(s).shape;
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
    Outcome<Combined> do_combine(Op op, const Shape &sa, const Shape &sb,
                                 const CombineOptions &options) const override {
        TopoDS_Shape a = open<Taken>(sa).shape, b = open<Taken>(sb).shape;
        std::unique_ptr<BRepAlgoAPI_BooleanOperation> made;
        Taken result{{}, std::numeric_limits<double>::quiet_NaN(), nullptr};
        try {
            if (options.keep_operands) {
                a = BRepBuilderAPI_Copy(a).Shape();
                b = BRepBuilderAPI_Copy(b).Shape();
            }
            made = done(op, a, b);
            if (options.twice)
                made->Build();
            result.shape = made->Shape();
            if (options.trace && made->IsDone())
                result.own = std::make_shared<const OwnFaces>(own_faces(*made, open<Taken>(sa)));
        } catch (const Standard_Failure &e) {
            return Error{Error::Code::Failed,
                         std::string("OCCT ") + occt_failure_type(e) + ": " + occt_failure_message(e)};
        }
        if (!options.check || !made->IsDone())
            return Combined{wrap(std::move(result)), !made->IsDone(), {}, {}};
        // From here on there is a result, whatever comes of looking at it.
        try {
            Taken known = measured(result.shape, open<Taken>(sa));
            known.own = result.own;
            std::string why;
            if (op == Op::Difference)
                why = doubt(static_cast<BRepAlgoAPI_Cut &>(*made), a, closed_solids(b), Precision::Confusion(),
                            std::min(open<Taken>(sa).volume, open<Taken>(sb).volume));
            return Combined{wrap(std::move(known)), false, std::move(why), {}};
        } catch (const Standard_Failure &e) {
            return Combined{
                wrap(std::move(result)), false, {}, std::string("the check failed: ") + occt_failure_type(e)};
        }
    }
    Outcome<std::vector<Shape>> do_tool_faces(const Shape &s) const override {
        return inside<std::vector<Shape>>([&]() -> Outcome<std::vector<Shape>> {
            const Taken &t = open<Taken>(s);
            if (!t.own)
                return Error{Error::Code::BadInput, "not the result of a traced cut"};
            std::vector<Shape> out;
            for (TopExp_Explorer f(t.shape, TopAbs_FACE); f.More(); f.Next())
                if (!t.own->Contains(f.Current()))
                    out.push_back(hold(f.Current()));
            return out;
        });
    }
    Outcome<Shape> do_as_solids(const Shape &s) const override {
        return inside<Shape>([&]() -> Outcome<Shape> {
            const Taken &t = open<Taken>(s);
            const std::vector<TopoDS_Shape> solids = closed_solids(t.shape);
            Taken known = t.faces ? t : measured(t.shape, {});
            known.own = t.own;
            for (const TopoDS_Shape &one : solids)
                if (const double v = solids.size() == 1 ? known.volume : volume_in(known, one);
                    !(v > 0) || !std::isfinite(v))
                    return Error{Error::Code::BadInput, "a solid without a volume, or turned inside out"};
            return wrap(std::move(known));
        });
    }
    Outcome<double> do_close_volume(const Shape &s) const override {
        return inside<double>([&] {
            const TopoDS_Shape &shape = open<Taken>(s).shape;
            return has_solid(shape) ? close_volume_of(closed_solids(shape)) : 0.0;
        });
    }
    Outcome<Apart> do_apart(const Shape &s) const override {
        return inside<Apart>([&] { return occt::apart(closed_solids(open<Taken>(s).shape)); });
    }
};

const OcctKernel &the_kernel() {
    static const OcctKernel kernel;
    return kernel;
}

} // namespace

Shape from_handle(const ShapeHandle &h) {
    return the_kernel().hold(h.topods());
}

ShapeHandle to_handle(const Shape &s) {
    return ShapeHandle(OcctKernel::held(s));
}

Outcome<Made> make_handle(const Solid &s) {
    try {
        const Taken t = to_occt(s, Precision::Confusion(), false);
        return Made{ShapeHandle(t.shape), t.edges};
    } catch (const Refusal &r) {
        return r.error;
    } catch (const Standard_OutOfMemory &) {
        throw std::bad_alloc();
    } catch (const Standard_Failure &e) {
        return Error{Error::Code::Failed, occt_failure_type(e)};
    }
}

} // namespace occt

const Kernel &occt_kernel() {
    return occt::the_kernel();
}

} // namespace adacpp::kernel
