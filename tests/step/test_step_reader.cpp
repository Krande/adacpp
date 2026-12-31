// End-to-end test for the native STEP planar-B-rep resolver:
//   STEP text -> Part-21 parse -> NGEOM neutral records -> libtess2 mesh.
// Built by tests/ngeom/run.sh (links ngeom_tessellate.cpp + ngeom_boolean.cpp stub + libtess2).
#include <algorithm>
#include <array>
#include <cmath>
#include <cstdio>
#include <string>
#include <vector>

#include "ngeom_bspline.h"
#include "ngeom_decode.h"
#include "ngeom_encode.h"
#include "ngeom_surfaces.h"
#include "ngeom_tessellate.h"
#include "step_reader.h"

using namespace adacpp::step;
namespace ng = adacpp::ngeom;

static int g_fail = 0;
#define CHECK(cond, msg)                                                                                               \
    do {                                                                                                               \
        if (!(cond)) {                                                                                                 \
            std::printf("FAIL: %s  (%s:%d)\n", msg, __FILE__, __LINE__);                                               \
            ++g_fail;                                                                                                  \
        }                                                                                                              \
    } while (0)

static bool vclose(const ng::Vec3 &a, double x, double y, double z) {
    return std::abs(a.x - x) < 1e-9 && std::abs(a.y - y) < 1e-9 && std::abs(a.z - z) < 1e-9;
}

// A single planar triangular face wrapped as CLOSED_SHELL / MANIFOLD_SOLID_BREP (static storage,
// so the parsed Instances' string_views stay valid).
static const char *kTriSolid = "ISO-10303-21;\n"
                               "HEADER;\nENDSEC;\n"
                               "DATA;\n"
                               "#1=CARTESIAN_POINT('',(0.,0.,0.));\n"
                               "#2=CARTESIAN_POINT('',(1.,0.,0.));\n"
                               "#3=CARTESIAN_POINT('',(0.,1.,0.));\n"
                               "#11=VERTEX_POINT('',#1);\n"
                               "#12=VERTEX_POINT('',#2);\n"
                               "#13=VERTEX_POINT('',#3);\n"
                               "#20=DIRECTION('',(1.,0.,0.));\n"
                               "#21=DIRECTION('',(0.,0.,1.));\n"
                               "#30=VECTOR('',#20,1.);\n"
                               "#31=LINE('',#1,#30);\n"
                               "#41=EDGE_CURVE('',#11,#12,#31,.T.);\n"
                               "#42=EDGE_CURVE('',#12,#13,#31,.T.);\n"
                               "#43=EDGE_CURVE('',#13,#11,#31,.T.);\n"
                               "#51=ORIENTED_EDGE('',*,*,#41,.T.);\n"
                               "#52=ORIENTED_EDGE('',*,*,#42,.T.);\n"
                               "#53=ORIENTED_EDGE('',*,*,#43,.T.);\n"
                               "#60=EDGE_LOOP('',(#51,#52,#53));\n"
                               "#61=FACE_OUTER_BOUND('',#60,.T.);\n"
                               "#70=AXIS2_PLACEMENT_3D('',#1,#21,#20);\n"
                               "#71=PLANE('',#70);\n"
                               "#80=ADVANCED_FACE('tri',(#61),#71,.T.);\n"
                               "#90=CLOSED_SHELL('',(#80));\n"
                               "#100=MANIFOLD_SOLID_BREP('solid',#90);\n"
                               "ENDSEC;\nEND-ISO-10303-21;\n";

static void test_resolve_structure() {
    std::vector<Instance> store;
    ng::NgeomDoc doc = read_step_brep(kTriSolid, store);

    CHECK(doc.roots.size() == 1, "one solid root");
    if (doc.roots.empty())
        return;
    const ng::NgeomRoot &root = doc.roots[0];
    CHECK(root.id == "solid", "root id from MANIFOLD_SOLID_BREP name");
    CHECK(root.faces.size() == 1, "shell -> one face");
    if (root.faces.empty())
        return;
    const ng::FaceSurfaceN &f = *root.faces[0];
    CHECK(dynamic_cast<const ng::PlaneSurface *>(f.surface.get()) != nullptr, "face surface is a plane");
    CHECK(f.same_sense, "face same_sense");
    CHECK(f.bounds.size() == 1, "one face bound");
    if (f.bounds.empty())
        return;
    const ng::LoopN &lp = *f.bounds[0].loop;
    CHECK(!lp.is_poly && lp.edges.size() == 3, "edge loop with 3 edges");
    if (lp.edges.size() == 3) {
        CHECK(vclose(lp.edges[0].start, 0, 0, 0) && vclose(lp.edges[0].end, 1, 0, 0), "edge0 endpoints (V1->V2)");
        CHECK(vclose(lp.edges[1].start, 1, 0, 0) && vclose(lp.edges[1].end, 0, 1, 0), "edge1 endpoints (V2->V3)");
        CHECK(lp.edges[0].geometry == nullptr, "straight (LINE) edge -> null geometry");
    }
}

static void test_tessellate() {
    std::vector<Instance> store;
    ng::NgeomDoc doc = read_step_brep(kTriSolid, store);
    ng::TessParams tp;
    tp.deflection = 0.1;
    ng::TessMesh m = ng::tessellate_doc(doc, tp);

    CHECK(m.indices.size() == 3, "one triangle (3 indices)");
    CHECK(m.positions.size() >= 9, "at least 3 vertices");
    CHECK(m.groups.size() == 1 && m.groups[0].id == "solid", "one group, id=solid");
    // every vertex inside the unit triangle's bbox [0,1]^3 (z==0)
    bool inbox = true;
    for (size_t i = 0; i + 2 < m.positions.size(); i += 3) {
        float x = m.positions[i], y = m.positions[i + 1], z = m.positions[i + 2];
        if (x < -1e-5 || x > 1 + 1e-5 || y < -1e-5 || y > 1 + 1e-5 || std::abs(z) > 1e-5)
            inbox = false;
    }
    CHECK(inbox, "vertices within the unit triangle bbox");
}

// Four ADVANCED_FACEs, each on a different analytic surface, sharing one POLY_LOOP bound.
static const char *kCurvedSolid = "ISO-10303-21;\nHEADER;\nENDSEC;\nDATA;\n"
                                  "#1=CARTESIAN_POINT('',(0.,0.,0.));\n"
                                  "#2=CARTESIAN_POINT('',(1.,0.,0.));\n"
                                  "#3=CARTESIAN_POINT('',(1.,1.,0.));\n"
                                  "#4=CARTESIAN_POINT('',(0.,1.,0.));\n"
                                  "#5=DIRECTION('',(0.,0.,1.));\n"
                                  "#6=DIRECTION('',(1.,0.,0.));\n"
                                  "#7=AXIS2_PLACEMENT_3D('',#1,#5,#6);\n"
                                  "#10=POLY_LOOP('',(#1,#2,#3,#4));\n"
                                  "#11=FACE_OUTER_BOUND('',#10,.T.);\n"
                                  "#20=CYLINDRICAL_SURFACE('',#7,2.);\n"
                                  "#21=CONICAL_SURFACE('',#7,2.,0.5);\n"
                                  "#22=SPHERICAL_SURFACE('',#7,3.);\n"
                                  "#23=TOROIDAL_SURFACE('',#7,5.,1.);\n"
                                  "#30=ADVANCED_FACE('cyl',(#11),#20,.T.);\n"
                                  "#31=ADVANCED_FACE('con',(#11),#21,.T.);\n"
                                  "#32=ADVANCED_FACE('sph',(#11),#22,.T.);\n"
                                  "#33=ADVANCED_FACE('tor',(#11),#23,.T.);\n"
                                  "#40=CLOSED_SHELL('',(#30,#31,#32,#33));\n"
                                  "#50=MANIFOLD_SOLID_BREP('curved',#40);\n"
                                  "ENDSEC;\nEND-ISO-10303-21;\n";

static void test_curved_surfaces_and_polyloop() {
    std::vector<Instance> store;
    ng::NgeomDoc doc = read_step_brep(kCurvedSolid, store);
    CHECK(doc.roots.size() == 1 && doc.roots[0].faces.size() == 4, "curved solid: 4 faces");
    if (doc.roots.empty() || doc.roots[0].faces.size() != 4)
        return;
    auto &fs = doc.roots[0].faces;
    auto *cyl = dynamic_cast<const ng::CylinderSurface *>(fs[0]->surface.get());
    auto *con = dynamic_cast<const ng::ConeSurface *>(fs[1]->surface.get());
    auto *sph = dynamic_cast<const ng::SphereSurface *>(fs[2]->surface.get());
    auto *tor = dynamic_cast<const ng::TorusSurface *>(fs[3]->surface.get());
    CHECK(cyl && std::abs(cyl->r - 2.0) < 1e-9, "cylinder surface + radius");
    CHECK(con && std::abs(con->r0 - 2.0) < 1e-9 && std::abs(con->semi_angle - 0.5) < 1e-9, "cone surface + params");
    CHECK(sph && std::abs(sph->r - 3.0) < 1e-9, "sphere surface + radius");
    CHECK(tor && std::abs(tor->R - 5.0) < 1e-9 && std::abs(tor->r - 1.0) < 1e-9, "torus surface + radii");
    // POLY_LOOP bound
    const ng::LoopN &lp = *fs[0]->bounds[0].loop;
    CHECK(lp.is_poly && lp.polygon.size() == 4, "poly-loop bound with 4 points");
    if (lp.polygon.size() == 4)
        CHECK(vclose(lp.polygon[2], 1, 1, 0), "poly-loop point 2");
}

// A single conical face whose semi-angle (45) is declared in DEGREES via a CONVERSION_BASED_UNIT
// plane-angle unit. The reader must convert it to radians (pi/4), not read 45 as radians — the
// latter produces a garbage cone that tessellates to nothing (the GeneratorSet dropped-faces bug).
static const char *kDegreeConeSolid =
    "ISO-10303-21;\nHEADER;\nENDSEC;\nDATA;\n"
    "#1=CARTESIAN_POINT('',(0.,0.,0.));\n"
    "#2=CARTESIAN_POINT('',(1.,0.,0.));\n"
    "#3=CARTESIAN_POINT('',(1.,1.,0.));\n"
    "#4=CARTESIAN_POINT('',(0.,1.,0.));\n"
    "#5=DIRECTION('',(0.,0.,1.));\n"
    "#6=DIRECTION('',(1.,0.,0.));\n"
    "#7=AXIS2_PLACEMENT_3D('',#1,#5,#6);\n"
    "#10=POLY_LOOP('',(#1,#2,#3,#4));\n"
    "#11=FACE_OUTER_BOUND('',#10,.T.);\n"
    "#21=CONICAL_SURFACE('',#7,2.,45.);\n"
    "#31=ADVANCED_FACE('con',(#11),#21,.T.);\n"
    "#40=CLOSED_SHELL('',(#31));\n"
    "#50=MANIFOLD_SOLID_BREP('cone',#40);\n"
    "#22=(NAMED_UNIT(*)PLANE_ANGLE_UNIT()SI_UNIT($,.RADIAN.));\n"
    "#24=PLANE_ANGLE_MEASURE_WITH_UNIT(PLANE_ANGLE_MEASURE(0.017453292519943295),#22);\n"
    "#28=(CONVERSION_BASED_UNIT('DEGREE',#24)NAMED_UNIT(#22)PLANE_ANGLE_UNIT());\n"
    "ENDSEC;\nEND-ISO-10303-21;\n";

static void test_degree_angle_unit() {
    std::vector<Instance> store;
    ng::NgeomDoc doc = read_step_brep(kDegreeConeSolid, store);
    CHECK(doc.roots.size() == 1 && doc.roots[0].faces.size() == 1, "degree-cone solid: 1 face");
    if (doc.roots.empty() || doc.roots[0].faces.empty())
        return;
    auto *con = dynamic_cast<const ng::ConeSurface *>(doc.roots[0].faces[0]->surface.get());
    CHECK(con && std::abs(con->r0 - 2.0) < 1e-9, "cone radius 2");
    // 45 DEGREE -> pi/4 rad; read as radians it would stay 45 and the cone would tessellate empty.
    CHECK(con && std::abs(con->semi_angle - 0.78539816339744831) < 1e-6, "semi-angle 45 DEG -> pi/4 rad");
}

// A circular disk: a planar face bounded by one full-circle EDGE_CURVE (CIRCLE geometry).
static const char *kDiskSolid = "ISO-10303-21;\nHEADER;\nENDSEC;\nDATA;\n"
                                "#1=CARTESIAN_POINT('',(0.,0.,0.));\n"
                                "#2=CARTESIAN_POINT('',(2.,0.,0.));\n"
                                "#3=VERTEX_POINT('',#2);\n"
                                "#4=DIRECTION('',(0.,0.,1.));\n"
                                "#5=DIRECTION('',(1.,0.,0.));\n"
                                "#6=AXIS2_PLACEMENT_3D('',#1,#4,#5);\n"
                                "#7=CIRCLE('',#6,2.);\n"
                                "#8=EDGE_CURVE('',#3,#3,#7,.T.);\n"
                                "#9=ORIENTED_EDGE('',*,*,#8,.T.);\n"
                                "#10=EDGE_LOOP('',(#9));\n"
                                "#11=FACE_OUTER_BOUND('',#10,.T.);\n"
                                "#12=PLANE('',#6);\n"
                                "#13=ADVANCED_FACE('disk',(#11),#12,.T.);\n"
                                "#14=CLOSED_SHELL('',(#13));\n"
                                "#15=MANIFOLD_SOLID_BREP('disk',#14);\n"
                                "ENDSEC;\nEND-ISO-10303-21;\n";

static void test_conic_edge() {
    std::vector<Instance> store;
    ng::NgeomDoc doc = read_step_brep(kDiskSolid, store);
    CHECK(doc.roots.size() == 1 && doc.roots[0].faces.size() == 1, "disk: one face");
    if (doc.roots.empty() || doc.roots[0].faces.empty())
        return;
    const ng::LoopN &lp = *doc.roots[0].faces[0]->bounds[0].loop;
    CHECK(!lp.is_poly && lp.edges.size() == 1, "edge loop with one (circular) edge");
    if (!lp.edges.empty()) {
        auto *circ = dynamic_cast<const ng::CircleCurve *>(lp.edges[0].geometry.get());
        CHECK(circ && std::abs(circ->r - 2.0) < 1e-9, "edge geometry is a circle, r=2");
    }
    // tessellate: a disk discretizes to many triangles, all within radius 2
    ng::TessParams tp;
    tp.deflection = 0.02;
    ng::TessMesh m = ng::tessellate_doc(doc, tp);
    CHECK(m.indices.size() > 3, "disk tessellates to many triangles");
    bool inr = m.positions.size() >= 9;
    for (size_t i = 0; i + 2 < m.positions.size(); i += 3) {
        float x = m.positions[i], y = m.positions[i + 1];
        if (std::sqrt(x * x + y * y) > 2.0 + 1e-3)
            inr = false;
    }
    CHECK(inr, "disk vertices within radius 2");
}

// A tiny planar sliver bounded by a short arc of a very eccentric ELLIPSE (165.8 x 3.86) plus two
// lines. Vertex #2 sits 0.0003 off the ellipse (well inside any STEP tolerance), 0.0041 further
// along it than #1. The eccentric-anomaly guess atan2(y/ry, x/rx) puts #2 slightly BEHIND #1 —
// dividing by the radii inflates the off-curve error 43x relative to the along-curve offset — so
// the .T. edge #1 -> #2 used to wrap the long way round the whole ellipse, and the face boundary
// became a ~330-long loop. (Seen on a vendor robot STEP, where it bounded a near-cylindrical cone
// face that then tessellated out to the cone apex 4 m away.)
static const char *kEllipseSliver = "ISO-10303-21;\nHEADER;\nENDSEC;\nDATA;\n"
                                    "#1=CARTESIAN_POINT('',(146.64043956,-1.80127146,0.));\n"
                                    "#2=CARTESIAN_POINT('',(146.64453956,-1.80139846,0.));\n"
                                    "#3=CARTESIAN_POINT('',(146.14043956,-1.30127146,0.));\n"
                                    "#4=CARTESIAN_POINT('',(0.,0.,0.));\n"
                                    "#11=VERTEX_POINT('',#1);\n"
                                    "#12=VERTEX_POINT('',#2);\n"
                                    "#13=VERTEX_POINT('',#3);\n"
                                    "#20=DIRECTION('',(0.,0.,1.));\n"
                                    "#21=DIRECTION('',(1.,0.,0.));\n"
                                    "#22=AXIS2_PLACEMENT_3D('',#4,#20,#21);\n"
                                    "#23=ELLIPSE('',#22,165.8,3.86);\n"
                                    "#24=VECTOR('',#21,1.);\n"
                                    "#25=LINE('',#4,#24);\n"
                                    "#31=EDGE_CURVE('',#11,#12,#23,.T.);\n"
                                    "#32=EDGE_CURVE('',#12,#13,#25,.T.);\n"
                                    "#33=EDGE_CURVE('',#13,#11,#25,.T.);\n"
                                    "#41=ORIENTED_EDGE('',*,*,#31,.T.);\n"
                                    "#42=ORIENTED_EDGE('',*,*,#32,.T.);\n"
                                    "#43=ORIENTED_EDGE('',*,*,#33,.T.);\n"
                                    "#50=EDGE_LOOP('',(#41,#42,#43));\n"
                                    "#51=FACE_OUTER_BOUND('',#50,.T.);\n"
                                    "#52=PLANE('',#22);\n"
                                    "#53=ADVANCED_FACE('sliver',(#51),#52,.T.);\n"
                                    "#54=OPEN_SHELL('',(#53));\n"
                                    "#55=SHELL_BASED_SURFACE_MODEL('',(#54));\n"
                                    "ENDSEC;\nEND-ISO-10303-21;\n";

static void test_eccentric_ellipse_arc() {
    // Unit level: the arc between the two vertices is the short one (~0.0041), not the ~667-long
    // complement round the ellipse.
    ng::Frame f = ng::Frame::from_axis_ref(ng::Vec3{0, 0, 0}, ng::Vec3{0, 0, 1}, ng::Vec3{1, 0, 0});
    ng::Vec3 a{146.64043956, -1.80127146, 0.0}, b{146.64453956, -1.80139846, 0.0};
    std::vector<ng::Vec3> arc = ng::discretize_arc(f, 165.8, 3.86, a, b, 0.01, 0.35);
    double len = 0;
    for (size_t i = 1; i < arc.size(); ++i)
        len += (arc[i] - arc[i - 1]).norm();
    CHECK(len < 0.01, "eccentric ellipse: short arc between nearby vertices");
    // The projection lands ON the ellipse nearest the vertex, and a circle is untouched.
    double t = ng::ellipse_param(165.8, 3.86, b.x, b.y);
    ng::Vec3 pb{165.8 * std::cos(t), 3.86 * std::sin(t), 0.0};
    CHECK((pb - b).norm() < 4e-4, "ellipse_param: nearest point within the vertex's off-curve distance");
    CHECK(std::abs(ng::ellipse_param(2.0, 2.0, 1.0, 1.0) - std::atan2(1.0, 1.0)) < 1e-15,
          "ellipse_param: circle == atan2");

    // End to end: STEP text -> native reader -> libtess2. Every vertex stays on the ~0.7 sliver.
    std::vector<Instance> store;
    ng::NgeomDoc doc = read_step_brep(kEllipseSliver, store);
    CHECK(doc.roots.size() == 1 && doc.roots[0].faces.size() == 1, "ellipse sliver: one face");
    ng::TessParams tp;
    tp.deflection = 0.05;
    ng::TessMesh m = ng::tessellate_doc(doc, tp);
    CHECK(m.indices.size() >= 3, "ellipse sliver tessellates");
    bool local = true;
    for (size_t i = 0; i + 2 < m.positions.size(); i += 3) {
        if (m.positions[i] < 146.1 || m.positions[i] > 146.7 || m.positions[i + 1] < -1.9 ||
            m.positions[i + 1] > -1.2 || std::abs(m.positions[i + 2]) > 1e-6)
            local = false;
    }
    CHECK(local, "ellipse sliver: no vertex leaves the face (no wrap round the ellipse)");
}

// One face on a simple (non-rational) B_SPLINE_SURFACE_WITH_KNOTS and one on a rational complex
// record (weights ((1,1),(1,2))) — both a 2x2 degree-1 patch over the unit square.
static const char *kBSplineSurf =
    "ISO-10303-21;\nHEADER;\nENDSEC;\nDATA;\n"
    "#1=CARTESIAN_POINT('',(0.,0.,0.));\n"
    "#2=CARTESIAN_POINT('',(1.,0.,0.));\n"
    "#3=CARTESIAN_POINT('',(0.,1.,0.));\n"
    "#4=CARTESIAN_POINT('',(1.,1.,0.));\n"
    "#10=B_SPLINE_SURFACE_WITH_KNOTS('',1,1,((#1,#2),(#3,#4)),.UNSPECIFIED.,.F.,.F.,.F.,"
    "(2,2),(2,2),(0.,1.),(0.,1.),.UNSPECIFIED.);\n"
    "#11=POLY_LOOP('',(#1,#2,#4,#3));\n"
    "#12=FACE_OUTER_BOUND('',#11,.T.);\n"
    "#13=ADVANCED_FACE('s1',(#12),#10,.T.);\n"
    "#20=(BOUNDED_SURFACE()B_SPLINE_SURFACE(1,1,((#1,#2),(#3,#4)),.UNSPECIFIED.,.F.,.F.,.F.)"
    "B_SPLINE_SURFACE_WITH_KNOTS((2,2),(2,2),(0.,1.),(0.,1.),.UNSPECIFIED.)"
    "RATIONAL_B_SPLINE_SURFACE(((1.,1.),(1.,2.)))GEOMETRIC_REPRESENTATION_ITEM()REPRESENTATION_ITEM('')SURFACE());\n"
    "#21=ADVANCED_FACE('s2',(#12),#20,.T.);\n"
    "#30=CLOSED_SHELL('',(#13,#21));\n"
    "#40=MANIFOLD_SOLID_BREP('bspl',#30);\n"
    "ENDSEC;\nEND-ISO-10303-21;\n";

static void test_bspline_surfaces() {
    std::vector<Instance> store;
    ng::NgeomDoc doc = read_step_brep(kBSplineSurf, store);
    CHECK(doc.roots.size() == 1 && doc.roots[0].faces.size() == 2, "bspline solid: 2 faces");
    if (doc.roots.empty() || doc.roots[0].faces.size() != 2)
        return;
    auto *s1 = dynamic_cast<const ng::BSplineSurface *>(doc.roots[0].faces[0]->surface.get());
    CHECK(s1 && s1->u_degree == 1 && s1->v_degree == 1 && s1->nu == 2 && s1->nv == 2, "simple bspline degree/grid");
    CHECK(s1 && s1->weights.empty(), "non-rational -> no weights");
    CHECK(s1 && s1->ctrl.size() == 4 && std::abs(s1->ctrl[3].x - 1.0) < 1e-9 && std::abs(s1->ctrl[3].y - 1.0) < 1e-9,
          "control grid row-major");
    auto *s2 = dynamic_cast<const ng::BSplineSurface *>(doc.roots[0].faces[1]->surface.get());
    CHECK(s2 && s2->weights.size() == 4 && std::abs(s2->weights[3] - 2.0) < 1e-9, "rational complex record weights");
    // a 2x2 degree-1 patch over the unit square tessellates to triangles
    ng::TessParams tp;
    tp.deflection = 0.1;
    ng::TessMesh m = ng::tessellate_doc(doc, tp);
    CHECK(m.indices.size() >= 6, "bspline patches tessellate to triangles");
}

// A planar face whose single boundary edge is a degree-2 B_SPLINE_CURVE_WITH_KNOTS.
static const char *kBSplineEdge = "ISO-10303-21;\nHEADER;\nENDSEC;\nDATA;\n"
                                  "#1=CARTESIAN_POINT('',(0.,0.,0.));\n"
                                  "#2=CARTESIAN_POINT('',(0.5,1.,0.));\n"
                                  "#3=CARTESIAN_POINT('',(1.,0.,0.));\n"
                                  "#4=VERTEX_POINT('',#1);\n"
                                  "#5=VERTEX_POINT('',#3);\n"
                                  "#6=B_SPLINE_CURVE_WITH_KNOTS('',2,(#1,#2,#3),.UNSPECIFIED.,.F.,.F.,"
                                  "(3,3),(0.,1.),.UNSPECIFIED.);\n"
                                  "#7=EDGE_CURVE('',#4,#5,#6,.T.);\n"
                                  "#8=ORIENTED_EDGE('',*,*,#7,.T.);\n"
                                  "#9=EDGE_LOOP('',(#8));\n"
                                  "#10=FACE_OUTER_BOUND('',#9,.T.);\n"
                                  "#11=DIRECTION('',(0.,0.,1.));\n"
                                  "#12=DIRECTION('',(1.,0.,0.));\n"
                                  "#13=AXIS2_PLACEMENT_3D('',#1,#11,#12);\n"
                                  "#14=PLANE('',#13);\n"
                                  "#15=ADVANCED_FACE('be',(#10),#14,.T.);\n"
                                  "#16=CLOSED_SHELL('',(#15));\n"
                                  "#17=MANIFOLD_SOLID_BREP('bedge',#16);\n"
                                  "ENDSEC;\nEND-ISO-10303-21;\n";

static void test_bspline_edge_curve() {
    std::vector<Instance> store;
    ng::NgeomDoc doc = read_step_brep(kBSplineEdge, store);
    CHECK(doc.roots.size() == 1 && doc.roots[0].faces.size() == 1, "bspline-edge solid: one face");
    if (doc.roots.empty() || doc.roots[0].faces.empty())
        return;
    const ng::LoopN &lp = *doc.roots[0].faces[0]->bounds[0].loop;
    CHECK(!lp.is_poly && lp.edges.size() == 1, "edge loop with one (bspline) edge");
    if (!lp.edges.empty()) {
        auto *bc = dynamic_cast<const ng::BSplineCurve *>(lp.edges[0].geometry.get());
        CHECK(bc && bc->degree == 2 && bc->ctrl.size() == 3, "edge geometry is a degree-2 bspline, 3 ctrl pts");
    }
}

// The triangle solid + a STYLED_ITEM colour chain (RGB 0.2/0.4/0.6 via the usual
// PRESENTATION_STYLE_ASSIGNMENT -> ... -> FILL_AREA_STYLE_COLOUR -> COLOUR_RGB tree) and a
// millimetre LENGTH_UNIT complex record.
static const char *kColouredSolid = "ISO-10303-21;\nHEADER;\nENDSEC;\nDATA;\n"
                                    "#1=CARTESIAN_POINT('',(0.,0.,0.));\n"
                                    "#2=CARTESIAN_POINT('',(1.,0.,0.));\n"
                                    "#3=CARTESIAN_POINT('',(0.,1.,0.));\n"
                                    "#11=VERTEX_POINT('',#1);\n"
                                    "#12=VERTEX_POINT('',#2);\n"
                                    "#13=VERTEX_POINT('',#3);\n"
                                    "#41=EDGE_CURVE('',#11,#12,#11,.T.);\n"
                                    "#42=EDGE_CURVE('',#12,#13,#11,.T.);\n"
                                    "#43=EDGE_CURVE('',#13,#11,#11,.T.);\n"
                                    "#51=ORIENTED_EDGE('',*,*,#41,.T.);\n"
                                    "#52=ORIENTED_EDGE('',*,*,#42,.T.);\n"
                                    "#53=ORIENTED_EDGE('',*,*,#43,.T.);\n"
                                    "#60=EDGE_LOOP('',(#51,#52,#53));\n"
                                    "#61=FACE_OUTER_BOUND('',#60,.T.);\n"
                                    "#70=AXIS2_PLACEMENT_3D('',#1,$,$);\n"
                                    "#71=PLANE('',#70);\n"
                                    "#80=ADVANCED_FACE('',(#61),#71,.T.);\n"
                                    "#90=CLOSED_SHELL('',(#80));\n"
                                    "#100=MANIFOLD_SOLID_BREP('solid',#90);\n"
                                    "#101=COLOUR_RGB('',0.2,0.4,0.6);\n"
                                    "#102=FILL_AREA_STYLE_COLOUR('',#101);\n"
                                    "#103=FILL_AREA_STYLE('',(#102));\n"
                                    "#104=SURFACE_STYLE_FILL_AREA(#103);\n"
                                    "#105=SURFACE_SIDE_STYLE('',(#104));\n"
                                    "#106=SURFACE_STYLE_USAGE(.BOTH.,#105);\n"
                                    "#107=PRESENTATION_STYLE_ASSIGNMENT((#106));\n"
                                    "#108=STYLED_ITEM('',(#107),#100);\n"
                                    "#200=(LENGTH_UNIT()NAMED_UNIT(*)SI_UNIT(.MILLI.,.METRE.));\n"
                                    "ENDSEC;\nEND-ISO-10303-21;\n";

static void test_colour_and_units() {
    std::vector<Instance> store;
    ng::NgeomDoc doc = read_step_brep(kColouredSolid, store);
    CHECK(std::abs(doc.unit_scale - 0.001) < 1e-12, "millimetre length unit -> 0.001");
    CHECK(doc.roots.size() == 1, "one solid root");
    if (doc.roots.empty())
        return;
    const ng::NgeomRoot &r = doc.roots[0];
    CHECK(r.has_color, "STYLED_ITEM colour resolved onto the solid");
    CHECK(std::abs(r.cr - 0.2) < 1e-6 && std::abs(r.cg - 0.4) < 1e-6 && std::abs(r.cb - 0.6) < 1e-6 &&
              std::abs(r.ca - 1.0) < 1e-6,
          "colour rgba from the style tree");
}

// The triangle solid placed at +10x via a CDSR / SHAPE_REPRESENTATION_RELATIONSHIP /
// ITEM_DEFINED_TRANSFORMATION assembly chain (item_1 = identity in the child rep, item_2 = +10x in
// the parent rep -> world = inv(I) @ T(10,0,0)).
static const char *kAssemblySolid =
    "ISO-10303-21;\nHEADER;\nENDSEC;\nDATA;\n"
    "#1=CARTESIAN_POINT('',(0.,0.,0.));\n"
    "#2=CARTESIAN_POINT('',(1.,0.,0.));\n"
    "#3=CARTESIAN_POINT('',(0.,1.,0.));\n"
    "#11=VERTEX_POINT('',#1);\n"
    "#12=VERTEX_POINT('',#2);\n"
    "#13=VERTEX_POINT('',#3);\n"
    "#41=EDGE_CURVE('',#11,#12,#11,.T.);\n"
    "#42=EDGE_CURVE('',#12,#13,#11,.T.);\n"
    "#43=EDGE_CURVE('',#13,#11,#11,.T.);\n"
    "#51=ORIENTED_EDGE('',*,*,#41,.T.);\n"
    "#52=ORIENTED_EDGE('',*,*,#42,.T.);\n"
    "#53=ORIENTED_EDGE('',*,*,#43,.T.);\n"
    "#60=EDGE_LOOP('',(#51,#52,#53));\n"
    "#61=FACE_OUTER_BOUND('',#60,.T.);\n"
    "#70=AXIS2_PLACEMENT_3D('',#1,$,$);\n"
    "#71=PLANE('',#70);\n"
    "#80=ADVANCED_FACE('',(#61),#71,.T.);\n"
    "#90=CLOSED_SHELL('',(#80));\n"
    "#100=MANIFOLD_SOLID_BREP('solid',#90);\n"
    "#200=ADVANCED_BREP_SHAPE_REPRESENTATION('',(#100),$);\n"
    "#201=SHAPE_REPRESENTATION('child',(),$);\n"
    "#220=SHAPE_REPRESENTATION('root',(),$);\n"
    "#202=SHAPE_REPRESENTATION_RELATIONSHIP('','',#200,#201);\n"
    "#210=CARTESIAN_POINT('',(0.,0.,0.));\n"
    "#211=AXIS2_PLACEMENT_3D('',#210,$,$);\n"
    "#212=CARTESIAN_POINT('',(10.,0.,0.));\n"
    "#213=AXIS2_PLACEMENT_3D('',#212,$,$);\n"
    "#214=ITEM_DEFINED_TRANSFORMATION('','',#211,#213);\n"
    "#215=(REPRESENTATION_RELATIONSHIP('','',#201,#220)REPRESENTATION_RELATIONSHIP_WITH_TRANSFORMATION(#214)"
    "SHAPE_REPRESENTATION_RELATIONSHIP());\n"
    "#216=CONTEXT_DEPENDENT_SHAPE_REPRESENTATION(#215,$);\n"
    "#230=PRODUCT('id1','ChildPart','',());\n"
    "#231=PRODUCT_DEFINITION_FORMATION('','',#230);\n"
    "#232=PRODUCT_DEFINITION('design','',#231,$);\n"
    "#233=PRODUCT_DEFINITION_SHAPE('','',#232);\n"
    "#234=SHAPE_DEFINITION_REPRESENTATION(#233,#201);\n"
    "ENDSEC;\nEND-ISO-10303-21;\n";

static void test_assembly_transform() {
    std::vector<Instance> store;
    ng::NgeomDoc doc = read_step_brep(kAssemblySolid, store);
    CHECK(doc.roots.size() == 1 && doc.roots[0].faces.size() == 1, "placed solid resolves (1 face)");
    if (doc.roots.empty())
        return;
    const auto &t = doc.roots[0].transforms;
    CHECK(t.size() == 1, "one world placement");
    if (t.size() == 1) {
        const auto &m = t[0]; // column-major: translation in cols 12..14, rotation identity
        CHECK(std::abs(m[12] - 10.0f) < 1e-5 && std::abs(m[13]) < 1e-5 && std::abs(m[14]) < 1e-5, "translation = +10x");
        CHECK(std::abs(m[0] - 1.0f) < 1e-5 && std::abs(m[5] - 1.0f) < 1e-5 && std::abs(m[10] - 1.0f) < 1e-5 &&
                  std::abs(m[15] - 1.0f) < 1e-5,
              "rotation block is identity");
    }
    // instance path: root-first (rep_id, product_name) levels; child rep #201 resolves to its
    // PRODUCT name, the parent root rep #220 has no product -> asm_220.
    const auto &paths = doc.roots[0].instance_paths;
    CHECK(paths.size() == 1 && paths[0].size() == 2, "one path, two levels (root rep -> child rep)");
    if (paths.size() == 1 && paths[0].size() == 2) {
        CHECK(paths[0][0].first == 220, "root-first: parent rep 220 leads");
        CHECK(paths[0][1].first == 201 && paths[0][1].second == "ChildPart", "leaf level = child rep w/ PRODUCT name");
    }
}

// A placement about slanted axes, far away: 64-bit beside the 32-bit one of the root.
static void test_exact_placement() {
    std::string text = kAssemblySolid;
    const auto put = [&](const std::string &what, const std::string &with) {
        text.replace(text.find(what), what.size(), with);
    };
    put("#212=CARTESIAN_POINT('',(10.,0.,0.));\n#213=AXIS2_PLACEMENT_3D('',#212,$,$);\n",
        "#212=CARTESIAN_POINT('',(123456.789,-0.123456789,1000.001));\n#213=AXIS2_PLACEMENT_3D('',#212,#217,#218);\n"
        "#217=DIRECTION('',(1.,2.,3.));\n#218=DIRECTION('',(3.,1.,0.5));\n");
    const StreamIndex index{std::string_view(text)};
    Resolver r(index);
    r.build_metadata(index.lists);
    const ng::NgeomRoot root = r.resolve_root(100);
    const std::vector<Mat4> &exact = r.placements_of(100);
    CHECK(exact.size() == 1 && root.transforms.size() == 1, "one placement, in both widths");
    if (exact.size() != 1 || root.transforms.size() != 1)
        return;
    const auto off = [](const auto &m) { // the farthest that two axes are from right angles, or one from unit length
        double most = 0;
        for (int a = 0; a < 3; ++a)
            for (int b = 0; b < 3; ++b) {
                double dot = 0;
                for (int k = 0; k < 3; ++k)
                    dot += (double) m[a * 4 + k] * (double) m[b * 4 + k];
                most = std::max(most, std::abs(dot - (a == b)));
            }
        return most;
    };
    CHECK(off(exact[0]) < 1e-15, "axes at right angles");
    CHECK(off(root.transforms[0]) > 1e-9, "which 32 bits can't hold");
    CHECK(exact[0][12] == 123456.789 && exact[0][13] == -0.123456789 && exact[0][14] == 1000.001, "its place");
    for (int k = 0; k < 16; ++k)
        CHECK(root.transforms[0][k] == (float) exact[0][k], "the root has the same, rounded");
    CHECK(r.placements_of(80).empty(), "none for what isn't placed");
}

// The shells of a root: a solid with two hollows, whose shells are turned in two ways, and a surface model. The kind
// goes by the body, and what a shell is called by the shell: a closed one in a surface model is a sheet.
static void test_shells() {
    std::string text = kTriSolid;
    text.insert(text.find("ENDSEC;\nEND-ISO"), "#81=ADVANCED_FACE('a',(#61),#71,.T.);\n"
                                               "#82=ADVANCED_FACE('b',(#61),#71,.T.);\n"
                                               "#91=CLOSED_SHELL('',(#81,#82));\n"
                                               "#92=ORIENTED_CLOSED_SHELL('',*,#91,.F.);\n"
                                               "#93=ORIENTED_CLOSED_SHELL('',*,#90,.T.);\n"
                                               "#94=OPEN_SHELL('',(#81));\n"
                                               "#101=BREP_WITH_VOIDS('hollow',#90,(#92,#93));\n"
                                               "#102=SHELL_BASED_SURFACE_MODEL('sheets',(#94,#91));\n"
                                               "#95=ORIENTED_OPEN_SHELL('',*,#94,.F.);\n"
                                               "#103=SHELL_BASED_SURFACE_MODEL('turned',(#95));\n");
    using Kind = ng::ShellN::Kind;
    using Called = ng::ShellN::Called;
    struct Want {
        Kind kind;
        size_t first, count;
        Called called = Called::Closed;
    };
    const auto check = [](const ng::NgeomRoot &root, const std::vector<Want> &want, const char *what) {
        bool same = root.shells.size() == want.size();
        for (size_t i = 0; same && i < want.size(); ++i)
            same = root.shells[i].kind == want[i].kind && root.shells[i].first == want[i].first &&
                   root.shells[i].count == want[i].count && root.shells[i].called == want[i].called;
        CHECK(same, what);
    };
    const StreamIndex index{std::string_view(text)};
    for (const bool bounded : {false, true}) {
        Resolver r(index);
        if (bounded)
            r.enable_parse_cache_bounding();
        r.build_metadata(index.lists);
        check(r.resolve_root(100), {{Kind::Outer, 0, 1}}, "a solid");
        const ng::NgeomRoot hollow = r.resolve_root(101);
        check(hollow, {{Kind::Outer, 0, 1}, {Kind::Cavity, 1, 2}, {Kind::Cavity, 3, 1}}, "a solid with two hollows");
        CHECK(hollow.faces.size() == 4 && !hollow.faces[1]->same_sense && hollow.faces[3]->same_sense,
              "a hollow's faces, turned as its shell says");
        check(r.resolve_root(102), {{Kind::Sheet, 0, 1, Called::Open}, {Kind::Sheet, 1, 2}}, "a surface model");
        const ng::NgeomRoot turned = r.resolve_root(103);
        check(turned, {{Kind::Sheet, 0, 1, Called::Open}}, "an open shell that is turned");
        CHECK(turned.faces.size() == 1 && !turned.faces[0]->same_sense, "its face, turned as well");
    }
}

// Resolve -> encode -> decode round-trip: the re-encoded buffer must decode back to the same
// neutral structure (validates ngeom_encode.h, incl. B-spline knot RLE).
static void test_ngeom_roundtrip() {
    // curved solid: 4 analytic surfaces survive the round-trip with the right types
    {
        std::vector<Instance> store;
        ng::NgeomDoc doc = read_step_brep(kCurvedSolid, store);
        std::vector<uint8_t> buf = ng::encode(doc);
        ng::NgeomDoc doc2 = ng::decode(buf.data(), buf.size());
        CHECK(doc2.roots.size() == 1 && doc2.roots[0].faces.size() == 4, "roundtrip: 4 faces");
        if (!doc2.roots.empty() && doc2.roots[0].faces.size() == 4) {
            auto &fs = doc2.roots[0].faces;
            CHECK(dynamic_cast<const ng::CylinderSurface *>(fs[0]->surface.get()), "roundtrip cylinder");
            CHECK(dynamic_cast<const ng::ConeSurface *>(fs[1]->surface.get()), "roundtrip cone");
            CHECK(dynamic_cast<const ng::SphereSurface *>(fs[2]->surface.get()), "roundtrip sphere");
            CHECK(dynamic_cast<const ng::TorusSurface *>(fs[3]->surface.get()), "roundtrip torus");
        }
    }
    // bspline solid: degree/grid + rational weights survive (knot RLE inverts expand_knots)
    {
        std::vector<Instance> store;
        ng::NgeomDoc doc = read_step_brep(kBSplineSurf, store);
        std::vector<uint8_t> buf = ng::encode(doc);
        ng::NgeomDoc doc2 = ng::decode(buf.data(), buf.size());
        CHECK(doc2.roots.size() == 1 && doc2.roots[0].faces.size() == 2, "roundtrip: 2 bspline faces");
        if (!doc2.roots.empty() && doc2.roots[0].faces.size() == 2) {
            auto *s1 = dynamic_cast<const ng::BSplineSurface *>(doc2.roots[0].faces[0]->surface.get());
            CHECK(s1 && s1->u_degree == 1 && s1->nu == 2 && s1->nv == 2, "roundtrip bspline degree/grid");
            auto *s2 = dynamic_cast<const ng::BSplineSurface *>(doc2.roots[0].faces[1]->surface.get());
            CHECK(s2 && s2->weights.size() == 4 && std::abs(s2->weights[3] - 2.0) < 1e-9, "roundtrip rational weights");
        }
    }
    // conic edge: the CIRCLE edge geometry survives
    {
        std::vector<Instance> store;
        ng::NgeomDoc doc = read_step_brep(kDiskSolid, store);
        std::vector<uint8_t> buf = ng::encode(doc);
        ng::NgeomDoc doc2 = ng::decode(buf.data(), buf.size());
        CHECK(!doc2.roots.empty() && doc2.roots[0].faces.size() == 1, "roundtrip disk face");
        if (!doc2.roots.empty() && !doc2.roots[0].faces.empty()) {
            const ng::LoopN &lp = *doc2.roots[0].faces[0]->bounds[0].loop;
            CHECK(!lp.edges.empty() && dynamic_cast<const ng::CircleCurve *>(lp.edges[0].geometry.get()),
                  "roundtrip circle edge geometry");
        }
    }
}

// Its relation the other way round, once more by an operator that mirrors and doubles, and by a map in a map.
static std::string placed_in_several_ways() {
    std::string text = kAssemblySolid;
    const std::string end = "ENDSEC;\nEND-ISO-10303-21;\n", relation = "'',#201,#220)";
    text.erase(text.rfind(end));
    text.replace(text.find(relation), relation.size(), "'',#220,#201)");
    const std::string named = "(#215,$)";
    text.replace(text.find(named), named.size(), "(#215,#242)");
    const std::string empty = "'root',()";
    text.replace(text.find(empty), empty.size(), "'root',(#213,#264,#265)");
    const std::string child = "'child',()";
    text.replace(text.find(child), child.size(), "'child',(#211)");
    return text +
           "#235=PRODUCT_DEFINITION('design','',#231,$);\n"
           "#236=PRODUCT_DEFINITION_SHAPE('','',#235);\n"
           "#237=SHAPE_DEFINITION_REPRESENTATION(#236,#220);\n"
           "#241=NEXT_ASSEMBLY_USAGE_OCCURRENCE('1','','',#235,#232,$);\n"
           "#242=PRODUCT_DEFINITION_SHAPE('','',#241);\n"
           "#243=DIRECTION('',(-1.,0.,0.));\n"
           "#244=DIRECTION('',(0.,1.,0.));\n"
           "#245=DIRECTION('',(0.,0.,1.));\n"
           "#246=CARTESIAN_TRANSFORMATION_OPERATOR_3D('','','',#243,#244,#212,2.,#245);\n"
           "#247=(REPRESENTATION_RELATIONSHIP('','',#201,#220)REPRESENTATION_RELATIONSHIP_WITH_TRANSFORMATION(#246)"
           "SHAPE_REPRESENTATION_RELATIONSHIP());\n"
           "#248=CONTEXT_DEPENDENT_SHAPE_REPRESENTATION(#247,#242);\n"
           "#260=REPRESENTATION_MAP(#211,#201);\n"
           "#261=MAPPED_ITEM('',#260,#213);\n"
           "#262=SHAPE_REPRESENTATION('',(#261),$);\n"
           "#263=REPRESENTATION_MAP(#211,#262);\n"
           "#264=MAPPED_ITEM('',#263,#213);\n"
           "#265=MAPPED_ITEM('',#263,#246);\n" +
           end;
}

static void test_places() {
    std::vector<Instance> store;
    const ng::NgeomDoc doc = read_step_brep(placed_in_several_ways(), store);
    CHECK(doc.roots.size() == 1, "one solid");
    if (doc.roots.size() != 1)
        return;
    std::vector<std::array<float, 3>> found; // x of the origin and of the x axis, determinant
    for (const auto &m : doc.roots[0].transforms)
        found.push_back({m[12], m[0], m[0] * m[5] * m[10]});
    std::sort(found.begin(), found.end());
    const std::vector<std::array<float, 3>> want{{-10, -2, -8}, {10, -2, -8}, {10, 1, 1}, {20, 1, 1}};
    CHECK(found == want, "turned relation, mirror, map in a map");
}

// The streaming reader (offset index + per-solid lazy resolve) must produce roots identical to the
// full-parse path — same geometry + colour + transforms + paths — on every fixture.
static void test_streaming_parity() {
    const std::string placed = placed_in_several_ways();
    const char *fixtures[] = {kTriSolid,      kCurvedSolid,   kDiskSolid,    kBSplineSurf,
                              kColouredSolid, kAssemblySolid, placed.c_str()};
    for (const char *step : fixtures) {
        std::vector<Instance> store;
        ng::NgeomDoc full = read_step_brep(step, store);
        std::vector<ng::NgeomRoot> streamed;
        stream_step(step, [&](const ng::NgeomRoot &r, double) { streamed.push_back(r); });
        CHECK(streamed.size() == full.roots.size(), "stream root count == full");
        if (streamed.size() != full.roots.size())
            continue;
        for (size_t i = 0; i < streamed.size(); ++i) {
            const ng::NgeomRoot &a = streamed[i], &b = full.roots[i];
            CHECK(a.id == b.id && a.faces.size() == b.faces.size(), "stream geometry matches full");
            CHECK(a.has_color == b.has_color && std::abs(a.cr - b.cr) < 1e-6 && std::abs(a.cb - b.cb) < 1e-6,
                  "stream colour matches full");
            CHECK(a.transforms.size() == b.transforms.size() && a.instance_paths.size() == b.instance_paths.size(),
                  "stream transforms/paths match full");
            const auto sorted = [](auto list) { // the full parse has the occurrences in no order
                std::sort(list.begin(), list.end());
                return list;
            };
            CHECK(sorted(a.transforms) == sorted(b.transforms), "and are the same places");
            CHECK(sorted(a.instance_paths) == sorted(b.instance_paths), "and the same paths");
        }
    }
}

// Length-unit resolution: every place the reader needs a length scale goes through
// Resolver::length_unit_scale, so each variant here must give the same metres-per-unit through
// both the full-parse (read_step_brep) and the streaming (stream_step) path. The triangle solid
// sits in an ADVANCED_BREP_SHAPE_REPRESENTATION whose context (#509) carries `units` (#505 = the
// length unit the context assigns); `extra` adds unit/measure records around it.
static std::string unit_fixture(const std::string &units) {
    std::string s(kTriSolid);
    const std::string tail = "ENDSEC;\nEND-ISO-10303-21;\n";
    s.erase(s.rfind(tail));
    s += units;
    s += "#506=(NAMED_UNIT(*)PLANE_ANGLE_UNIT()SI_UNIT($,.RADIAN.));\n"
         "#509=(GEOMETRIC_REPRESENTATION_CONTEXT(3)GLOBAL_UNIT_ASSIGNED_CONTEXT((#505,#506))"
         "REPRESENTATION_CONTEXT('Context','3D'));\n"
         "#300=ADVANCED_BREP_SHAPE_REPRESENTATION('',(#100),#509);\n";
    s += tail;
    return s;
}

static void check_unit(const std::string &step, double want, const char *what) {
    std::vector<Instance> store;
    ng::NgeomDoc doc = read_step_brep(step, store);
    double streamed = -1.0;
    stream_step(step, [&](const ng::NgeomRoot &, double usc) { streamed = usc; });
    bool ok_full = std::abs(doc.unit_scale - want) <= 1e-12 * std::max(1.0, want);
    bool ok_stream = std::abs(streamed - want) <= 1e-12 * std::max(1.0, want);
    if (!ok_full || !ok_stream)
        std::printf("  %s: full=%.12g stream=%.12g want=%.12g\n", what, doc.unit_scale, streamed, want);
    CHECK(ok_full, what);
    CHECK(ok_stream, what);
}

static void test_length_units() {
    // SI forms: canonical order, NAMED_UNIT-first order with pretty-printed spacing, `$` prefix,
    // plain (simple-entity) SI_UNIT.
    check_unit(unit_fixture("#505=(LENGTH_UNIT()NAMED_UNIT(*)SI_UNIT(.MILLI.,.METRE.));\n"), 1e-3, "SI mm");
    check_unit(unit_fixture("#505= ( NAMED_UNIT(*) LENGTH_UNIT() SI_UNIT ( .MILLI. , .METRE. ) );\n"), 1e-3,
               "SI mm, NAMED_UNIT first + spaces");
    check_unit(unit_fixture("#505=(LENGTH_UNIT()NAMED_UNIT(*)SI_UNIT($,.METRE.));\n"), 1.0, "SI $ metre");
    check_unit(unit_fixture("#505=(LENGTH_UNIT()NAMED_UNIT(*)SI_UNIT(.CENTI.,.METRE.));\n"), 1e-2, "SI cm");
    check_unit(unit_fixture("#505=SI_UNIT(*,.MILLI.,.METRE.);\n"), 1e-3, "simple SI_UNIT mm");
    // Conversion-based millimetre whose base SI unit lists NAMED_UNIT first (the case the
    // first-sub-record classifier used to miss entirely -> unscaled).
    check_unit(unit_fixture("#505= (CONVERSION_BASED_UNIT('MILLIMETRE',#528)LENGTH_UNIT()NAMED_UNIT(#531));\n"
                            "#528=LENGTH_MEASURE_WITH_UNIT(LENGTH_MEASURE(1.0),#545);\n"
                            "#531=DIMENSIONAL_EXPONENTS(1.,0.,0.,0.,0.,0.,0.);\n"
                            "#545= (NAMED_UNIT(#531)LENGTH_UNIT()SI_UNIT(.MILLI.,.METRE.));\n"),
               1e-3, "conversion-based mm");
    // Inch = 25.4 x SI mm. The base mm record has the LOWER id here, so a "lowest-id length unit"
    // pick would wrongly return 0.001.
    check_unit(unit_fixture("#504=(LENGTH_UNIT()NAMED_UNIT(*)SI_UNIT(.MILLI.,.METRE.));\n"
                            "#503=LENGTH_MEASURE_WITH_UNIT(LENGTH_MEASURE(25.4),#504);\n"
                            "#505=(CONVERSION_BASED_UNIT('INCH',#503)LENGTH_UNIT()NAMED_UNIT(#531));\n"
                            "#531=DIMENSIONAL_EXPONENTS(1.,0.,0.,0.,0.,0.,0.);\n"),
               0.0254, "inch (base mm has lower id)");
    // Different sub-record order, base in metres with a `$` prefix.
    check_unit(unit_fixture("#505=(LENGTH_UNIT()NAMED_UNIT(*)CONVERSION_BASED_UNIT('INCH',#900));\n"
                            "#900=LENGTH_MEASURE_WITH_UNIT(LENGTH_MEASURE(0.0254),#901);\n"
                            "#901=(LENGTH_UNIT()NAMED_UNIT(*)SI_UNIT($,.METRE.));\n"),
               0.0254, "inch, LENGTH_UNIT first, metre base");
    // Recursive: foot = 12 x (inch = 25.4 x mm).
    check_unit(unit_fixture("#505=(CONVERSION_BASED_UNIT('FOOT',#900)LENGTH_UNIT()NAMED_UNIT(*));\n"
                            "#900=LENGTH_MEASURE_WITH_UNIT(LENGTH_MEASURE(12.),#901);\n"
                            "#901=(CONVERSION_BASED_UNIT('INCH',#902)LENGTH_UNIT()NAMED_UNIT(*));\n"
                            "#902=LENGTH_MEASURE_WITH_UNIT(LENGTH_MEASURE(25.4),#903);\n"
                            "#903=(LENGTH_UNIT()NAMED_UNIT(*)SI_UNIT(.MILLI.,.METRE.));\n"),
               0.3048, "foot -> inch -> mm (recursive)");
    // A user-named unit is resolved from its measure, not its name.
    check_unit(unit_fixture("#505=(CONVERSION_BASED_UNIT('decimetre-ish',#900)LENGTH_UNIT()NAMED_UNIT(*));\n"
                            "#900=LENGTH_MEASURE_WITH_UNIT(LENGTH_MEASURE(100.),#901);\n"
                            "#901=(LENGTH_UNIT()NAMED_UNIT(*)SI_UNIT(.MILLI.,.METRE.));\n"),
               0.1, "custom-named unit from its measure");
    // Unresolvable measure -> fall back to the unit's name.
    check_unit(unit_fixture("#505=(CONVERSION_BASED_UNIT('INCH',#900)LENGTH_UNIT()NAMED_UNIT(*));\n"), 0.0254,
               "inch, dangling measure -> name fallback");
    // Two contexts: an unused metre context with a LOWER id than the one the geometry uses.
    check_unit(unit_fixture("#502=(LENGTH_UNIT()NAMED_UNIT(*)SI_UNIT($,.METRE.));\n"
                            "#507=(GEOMETRIC_REPRESENTATION_CONTEXT(3)GLOBAL_UNIT_ASSIGNED_CONTEXT((#502,#506))"
                            "REPRESENTATION_CONTEXT('Other','3D'));\n"
                            "#505=(CONVERSION_BASED_UNIT('INCH',#900)LENGTH_UNIT()NAMED_UNIT(*));\n"
                            "#900=LENGTH_MEASURE_WITH_UNIT(LENGTH_MEASURE(25.4),#901);\n"
                            "#901=(LENGTH_UNIT()NAMED_UNIT(*)SI_UNIT(.MILLI.,.METRE.));\n"),
               0.0254, "two contexts: the geometry rep's context wins");
    // No representation context at all: the bare unit records decide, and the SI base of a
    // conversion-based unit is not mistaken for the model unit.
    {
        std::string s(kTriSolid);
        const std::string tail = "ENDSEC;\nEND-ISO-10303-21;\n";
        s.erase(s.rfind(tail));
        s += "#504=(LENGTH_UNIT()NAMED_UNIT(*)SI_UNIT(.MILLI.,.METRE.));\n"
             "#503=LENGTH_MEASURE_WITH_UNIT(LENGTH_MEASURE(25.4),#504);\n"
             "#505=(CONVERSION_BASED_UNIT('INCH',#503)LENGTH_UNIT()NAMED_UNIT(*));\n";
        s += tail;
        check_unit(s, 0.0254, "no context: inch, base excluded");
    }
}

int main() {
    test_streaming_parity();
    test_resolve_structure();
    test_tessellate();
    test_curved_surfaces_and_polyloop();
    test_degree_angle_unit();
    test_conic_edge();
    test_eccentric_ellipse_arc();
    test_bspline_surfaces();
    test_bspline_edge_curve();
    test_colour_and_units();
    test_length_units();
    test_assembly_transform();
    test_exact_placement();
    test_places();
    test_shells();
    test_ngeom_roundtrip();
    if (g_fail == 0)
        std::printf("step reader: ALL PASS\n");
    else
        std::printf("step reader: %d FAILURES\n", g_fail);
    return g_fail == 0 ? 0 : 1;
}
