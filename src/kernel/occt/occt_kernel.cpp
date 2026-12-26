#include "occt_kernel.h"

#include <BOPAlgo_PaveFiller.hxx>
#include <BRepAlgoAPI_Common.hxx>
#include <BRepAlgoAPI_Cut.hxx>
#include <BRepAlgoAPI_Fuse.hxx>
#include <BRepCheck_Analyzer.hxx>
#include <BRepGProp.hxx>
#include <BRep_Tool.hxx>
#include <GProp_GProps.hxx>
#include <NCollection_List.hxx>
#include <Precision.hxx>
#include <ShapeUpgrade_UnifySameDomain.hxx>
#include <TopExp_Explorer.hxx>
#include <TopoDS.hxx>

#include "../../occt_compat.h"
#include "convert.h"

namespace adacpp::kernel {

namespace occt {

double volume_of(const TopoDS_Shape &s) {
    TopExp_Explorer v;
    if (!s.IsNull())
        v.Init(s, TopAbs_VERTEX);
    if (s.IsNull() || !v.More())
        return 0;
    GProp_GProps p(BRep_Tool::Pnt(TopoDS::Vertex(v.Current()))); // about a point of its own: digits, far away
    BRepGProp::VolumeProperties(s, p);
    return p.Mass();
}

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

// Faces that one surface was split into joined again, and the whole found valid.
Taken finished(const TopoDS_Shape &raw) {
    if (raw.IsNull() || !TopExp_Explorer(raw, TopAbs_SOLID).More())
        return {};
    ShapeUpgrade_UnifySameDomain unify(raw, true, true, false);
    unify.Build();
    if (BRepCheck_Analyzer(unify.Shape()).IsValid())
        return {unify.Shape(), volume_of(unify.Shape())};
    if (BRepCheck_Analyzer(raw).IsValid())
        return {raw, volume_of(raw)};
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
        return open<Taken>(s).volume;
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
                out.push_back(wrap(finished(done.Shape())));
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
