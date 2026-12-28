#include "check_cut.h"

#include <algorithm>
#include <cmath>
#include <map>
#include <memory>
#include <optional>

#include <BOPAlgo_Builder.hxx>
#include <BOPAlgo_PaveFiller.hxx>
#include <BOPDS_DS.hxx>
#include <BRepClass3d_SolidClassifier.hxx>
#include <BRepTools.hxx>
#include <BRepTopAdaptor_FClass2d.hxx>
#include <BRep_Tool.hxx>
#include <Bnd_Box.hxx>
#include <ElSLib.hxx>
#include <GeomAdaptor_Surface.hxx>
#include <NCollection_DataMap.hxx>
#include <NCollection_Map.hxx>
#include <ShapeAnalysis_Surface.hxx>
#include <TopExp_Explorer.hxx>
#include <TopTools_ShapeMapHasher.hxx>
#include <TopoDS.hxx>

namespace adacpp::kernel::occt {

namespace {

bool bounds(TopAbs_Orientation o) {
    return o == TopAbs_FORWARD || o == TopAbs_REVERSED;
}

// The faces of a result, and which of them come from where.
class Origins {
public:
    Origins(BRepAlgoAPI_Cut &cut, const TopoDS_Shape &solid) : builder_(*cut.Builder()) {
        for (TopExp_Explorer f(cut.Shape(), TopAbs_FACE); f.More(); f.Next()) {
            inner_ = inner_ || !bounds(f.Current().Orientation());
            result_.Bind(f.Current(), f.Current().Orientation());
        }
        if (!builder_.ShapesSD().IsEmpty()) // else no face can be both the solid's and a tool's
            for (TopExp_Explorer f(solid, TopAbs_FACE); f.More(); f.Next())
                each_part(f.Current(), [&](const TopoDS_Shape &part) { solid_.Add(part); });
    }
    // A face with the solid on both sides, or on none.
    bool has_inner_face() const {
        return inner_;
    }
    // f(part, its orientation in the result) for what the result has of a tool's face, and has from no other.
    template <class F> void each_left(const TopoDS_Shape &face, F &&f) const {
        each_part(face, [&](const TopoDS_Shape &part) {
            if (const TopAbs_Orientation *o = result_.Seek(part); o && !solid_.Contains(part))
                f(part, *o);
        });
    }

private:
    template <class F> void each_part(const TopoDS_Shape &face, F &&f) const {
        const auto one = [&](const TopoDS_Shape &part) {
            const TopoDS_Shape *same = builder_.ShapesSD().Seek(part);
            f(same ? *same : part);
        };
        if (const auto *parts = builder_.Images().Seek(face))
            for (const TopoDS_Shape &part : *parts)
                one(part);
        else
            one(face);
    }

    const BOPAlgo_Builder &builder_;
    NCollection_DataMap<TopoDS_Shape, TopAbs_Orientation, TopTools_ShapeMapHasher> result_;
    NCollection_Map<TopoDS_Shape, TopTools_ShapeMapHasher> solid_;
    bool inner_ = false;
};

// A face, asked in its parameters.
class FaceAt {
public:
    explicit FaceAt(const TopoDS_Face &f) : face_(f), surface_(BRep_Tool::Surface(f)), on_(surface_) {}

    gp_Pnt point(const gp_Pnt2d &q) const {
        return on_.Value(q.X(), q.Y());
    }
    gp_Pnt2d parameters(const gp_Pnt &p) {
        double u = 0, v = 0;
        switch (on_.GetType()) {
        case GeomAbs_Plane:
            ElSLib::Parameters(on_.Plane(), p, u, v);
            break;
        case GeomAbs_Cylinder:
            ElSLib::Parameters(on_.Cylinder(), p, u, v);
            break;
        case GeomAbs_Cone:
            ElSLib::Parameters(on_.Cone(), p, u, v);
            break;
        case GeomAbs_Sphere:
            ElSLib::Parameters(on_.Sphere(), p, u, v);
            break;
        case GeomAbs_Torus:
            ElSLib::Parameters(on_.Torus(), p, u, v);
            break;
        default:
            if (search_.IsNull())
                search_ = new ShapeAnalysis_Surface(surface_);
            return search_->ValueOfUV(p, 1e-6);
        }
        return {u, v};
    }
    // Out of the material; 0 at a pole.
    gp_Vec normal(const gp_Pnt2d &q) const {
        gp_Pnt p;
        gp_Vec u, v;
        on_.D1(q.X(), q.Y(), p, u, v);
        const gp_Vec n = u.Crossed(v);
        const double size = n.Magnitude();
        return size < 1e-12 ? gp_Vec(0, 0, 0) : n * ((face_.Orientation() == TopAbs_REVERSED ? -1 : 1) / size);
    }
    bool contains(const gp_Pnt2d &q) {
        if (!inside_)
            inside_ = std::make_unique<BRepTopAdaptor_FClass2d>(face_, CLOSE);
        return inside_->Perform(q) == TopAbs_IN;
    }
    // Whether the result has the face there; nothing on an edge.
    std::optional<bool> left(const gp_Pnt2d &q, const Origins &origins) {
        if (!asked_)
            origins.each_left(face_, [&](const TopoDS_Shape &part, TopAbs_Orientation) {
                left_.push_back(std::make_unique<BRepTopAdaptor_FClass2d>(TopoDS::Face(part), CLOSE));
            });
        asked_ = true;
        bool found = false;
        for (const auto &part : left_) {
            const TopAbs_State s = part->Perform(q);
            if (s == TopAbs_ON)
                return std::nullopt;
            found = found || s == TopAbs_IN;
        }
        return found;
    }
    // Up to `count` points of the face that lie in `box`, spread over it.
    std::vector<gp_Pnt2d> points_in(const Bnd_Box &box, size_t count) const {
        constexpr int DENSE = 12;
        double u0 = 0, u1 = 0, v0 = 0, v1 = 0;
        BRepTools::UVBounds(face_, u0, u1, v0, v1);
        std::vector<gp_Pnt2d> all, some;
        for (int i = 0; i < DENSE; ++i)
            for (int j = 0; j < DENSE; ++j) {
                const gp_Pnt2d q(u0 + (u1 - u0) * (i + 0.47) / DENSE, v0 + (v1 - v0) * (j + 0.53) / DENSE);
                if (!box.IsOut(point(q)))
                    all.push_back(q);
            }
        if (all.size() <= count)
            return all;
        constexpr double GOLDEN = 0.6180339887; // steps that spread over the grid, not along a line of it
        for (size_t i = 0; i < count; ++i)
            some.push_back(all[static_cast<size_t>(static_cast<double>(i * all.size()) * GOLDEN) % all.size()]);
        return some;
    }

private:
    static constexpr double CLOSE = 1e-9;
    TopoDS_Face face_;
    Handle(Geom_Surface) surface_;
    GeomAdaptor_Surface on_;
    Handle(ShapeAnalysis_Surface) search_;
    std::unique_ptr<BRepTopAdaptor_FClass2d> inside_;
    std::vector<std::unique_ptr<BRepTopAdaptor_FClass2d>> left_;
    bool asked_ = false;
};

class Doubts {
public:
    Doubts(BRepAlgoAPI_Cut &cut, const TopoDS_Shape &solid, double tolerance, double smallest)
        : cut_(cut), solid_(solid), found_(*cut.DSFiller()->PDS()), origins_(cut, solid),
          margin_(std::max(20 * tolerance, 1e-4 * std::cbrt(smallest))) {}

    std::string all(const std::vector<TopoDS_Shape> &tools) {
        if (origins_.has_inner_face())
            return "a face stands in the material of the result";
        for (const TopoDS_Shape &tool : tools) {
            bool turned = false;
            const bool left = left_by(tool, turned);
            if (turned)
                return "a tool's face looks into the tool";
            if (!left && overlooked(tool))
                return "a tool that meets the solid left nothing";
        }
        if (wrong_beside_edges())
            return "a tool's face is missing in the solid, or left outside it";
        if (const int open = open_edges())
            return "the result has " + std::to_string(open) + " open edges";
        return {};
    }

private:
    bool left_by(const TopoDS_Shape &tool, bool &turned) const {
        bool left = false;
        for (TopExp_Explorer f(tool, TopAbs_FACE); f.More(); f.Next())
            origins_.each_left(f.Current(), [&](const TopoDS_Shape &part, TopAbs_Orientation o) {
                left = true;
                TopLoc_Location a, b; // a part is turned as its face is, if it lies on the same surface
                turned =
                    turned || (o == f.Current().Orientation() && BRep_Tool::Surface(TopoDS::Face(f.Current()), a) ==
                                                                     BRep_Tool::Surface(TopoDS::Face(part), b));
            });
        return left;
    }

    const Bnd_Box &box_of(const TopoDS_Shape &face) const {
        return found_.ShapeInfo(found_.Index(face)).Box();
    }

    bool overlooked(const TopoDS_Shape &tool) {
        if (solid_box_.IsVoid())
            for (TopExp_Explorer f(solid_, TopAbs_FACE); f.More(); f.Next())
                solid_box_.Add(box_of(f.Current()));
        for (TopExp_Explorer f(tool, TopAbs_FACE); f.More(); f.Next()) {
            if (box_of(f.Current()).IsOut(solid_box_))
                continue;
            FaceAt face(TopoDS::Face(f.Current()));
            for (const gp_Pnt2d &q : face.points_in(solid_box_, 9))
                if (wrong_at(face, q))
                    return true;
        }
        return false;
    }

    // Whether the result has a tool's face where it lies outside the solid, or lacks it inside. No on or near a border.
    bool wrong_at(FaceAt &face, const gp_Pnt2d &q) {
        if (!face.contains(q))
            return false;
        const std::optional<bool> left = face.left(q, origins_);
        if (!left)
            return false;
        if (!classifier_)
            classifier_ = std::make_unique<BRepClass3d_SolidClassifier>(solid_);
        classifier_->Perform(face.point(q), margin_);
        const TopAbs_State s = classifier_->State();
        return (s == TopAbs_IN && !*left) || (s == TopAbs_OUT && *left);
    }

    FaceAt &face_at(int index) {
        auto &f = faces_[index];
        if (!f)
            f = std::make_unique<FaceAt>(TopoDS::Face(found_.Shape(index)));
        return *f;
    }

    bool wrong_beside_edges() {
        const int last_of_solid = found_.Range(0).Last();
        const auto &pairs = found_.InterfFF();
        for (int i = 0; i < static_cast<int>(pairs.Length()); ++i) {
            int a = 0, b = 0;
            pairs(i).Indices(a, b);
            if (a > b)
                std::swap(a, b);
            if (a > last_of_solid || b <= last_of_solid)
                continue;
            const auto &curves = pairs(i).Curves();
            for (int k = 0; k < static_cast<int>(curves.Length()); ++k)
                if (wrong_beside(curves(k), a, b))
                    return true;
        }
        return false;
    }

    // `on` is where the solid's face `a` and the tool's face `b` meet.
    bool wrong_beside(const BOPDS_Curve &on, int a, int b) {
        Handle(Geom_Curve) curve;
        double t0 = 0, t1 = 0;
        if (!on.PaveBlocks().IsEmpty()) {
            const Handle(BOPDS_PaveBlock) block = found_.RealPaveBlock(on.PaveBlocks().First());
            if (block->HasEdge())
                curve = BRep_Tool::Curve(TopoDS::Edge(found_.Shape(block->Edge())), t0, t1);
        }
        const bool edge = !curve.IsNull(); // else the curve was found and not used, or only partly lies on both
        if (!edge) {
            curve = on.Curve().Curve();
            if (curve.IsNull())
                return false;
            t0 = curve->FirstParameter();
            t1 = curve->LastParameter();
            if (on.Curve().HasBounds()) {
                gp_Pnt p, q;
                on.Curve().Bounds(t0, t1, p, q);
            }
        }
        if (Precision::IsInfinite(t0) || Precision::IsInfinite(t1))
            return false;
        const auto at = [&](double part) { return t0 + part * (t1 - t0); };
        const gp_Pnt middle = curve->Value(at(0.47));
        const double size = std::max(curve->Value(at(0.02)).Distance(middle), middle.Distance(curve->Value(t1)));
        if (size < 10 * margin_)
            return false;
        const double step = std::max(0.02 * size, 4 * margin_);
        for (const double part : {0.47, 0.2, 0.81}) {
            gp_Pnt p;
            gp_Vec along;
            curve->D1(at(part), p, along);
            if (along.Magnitude() > 1e-12 && wrong_beside(p, along.Normalized(), step, a, b, edge))
                return true;
            if (edge)
                break;
        }
        return false;
    }
    bool wrong_beside(const gp_Pnt &p, const gp_Vec &along, double step, int a, int b, bool edge) {
        if (!edge && (found_.ShapeInfo(a).Box().IsOut(p) || found_.ShapeInfo(b).Box().IsOut(p)))
            return false;
        FaceAt &solids = face_at(a), &tools = face_at(b);
        const gp_Pnt2d on_solid = solids.parameters(p), on_tool = tools.parameters(p);
        if (!edge && !(solids.contains(on_solid) && tools.contains(on_tool)))
            return false;
        const gp_Vec out = solids.normal(on_solid), aside = tools.normal(on_tool).Crossed(along);
        if (aside.Magnitude() < 0.1)
            return false;
        for (const double way : {step, -step}) {
            const gp_Pnt2d q = tools.parameters(p.Translated(aside * way));
            const std::optional<bool> left = tools.left(q, origins_);
            if (!left)
                continue;
            // Mostly the solid's face there tells; where it doesn't, or not what it should, the whole solid is asked.
            const double height = out.Dot(gp_Vec(p, tools.point(q)));
            if (!(std::abs(height) > 0.05 * step && *left == (height < 0)) && wrong_at(tools, q))
                return true;
        }
        return false;
    }

    int open_edges() const {
        int open = 0;
        for (TopExp_Explorer s(cut_.Shape(), TopAbs_SHELL); s.More(); s.Next()) {
            NCollection_DataMap<TopoDS_Shape, int, TopTools_ShapeMapHasher> balance;
            for (TopExp_Explorer e(s.Current(), TopAbs_EDGE); e.More(); e.Next()) {
                const TopAbs_Orientation o = e.Current().Orientation();
                if (!bounds(o) || BRep_Tool::Degenerated(TopoDS::Edge(e.Current())))
                    continue;
                const int way = o == TopAbs_FORWARD ? 1 : -1;
                if (int *n = balance.ChangeSeek(e.Current()))
                    *n += way;
                else
                    balance.Bind(e.Current(), way);
            }
            for (const int n : balance)
                open += n != 0;
        }
        return open;
    }

    BRepAlgoAPI_Cut &cut_;
    const TopoDS_Shape &solid_;
    BOPDS_DS &found_; // const but for its lists of pairs, which it gives to read as others to write
    Origins origins_;
    double margin_; // points nearer to the solid's border tell nothing
    Bnd_Box solid_box_;
    std::unique_ptr<BRepClass3d_SolidClassifier> classifier_;
    std::map<int, std::unique_ptr<FaceAt>> faces_;
};

} // namespace

std::string doubt(BRepAlgoAPI_Cut &cut, const TopoDS_Shape &solid, const std::vector<TopoDS_Shape> &tools,
                  double tolerance, double smallest) {
    return Doubts(cut, solid, tolerance, smallest).all(tools);
}

} // namespace adacpp::kernel::occt
