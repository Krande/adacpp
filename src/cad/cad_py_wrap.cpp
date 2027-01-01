#include "cad_py_wrap.h"
#include "ShapeHandle.h"
#include "../geom/Color.h"
#include "../geom/GroupReference.h"
#include "../geom/Mesh.h"
#include "../geom/MeshType.h"
#include "../geom/mesh_spike.h"
#include "../cadit/occt/static_param_guard.h"
#include "../cadit/occt/step_writer.h"
#include "../cadit/ifc/ngeom_taxonomy.h"
#include "../geom/neutral/ngeom_decode.h"
#include "../geom/neutral/ngeom_encode.h"
#include "../geom/neutral/ada_ext_schema.h" // GENERATED from the adapy ADA_EXT_data JSON schema
#include "../geom/neutral/ngeom_glb.h"
#include "../geom/neutral/ngeom_profile.h"
#include "step_to_glb_st.h"      // single-threaded, mmap-free STEP->GLB core (wasm/OPFS + native oracle)
#include "step_to_glb_stream.h"  // threaded OCC-free STEP->GLB core (shared with the STP2GLB CLI)
#include "clash_joints.h"        // beam-to-beam joint finding (shared with the wasm embind build)
#include "ifc_member_scan.h"     // member scan -> JSONL (shared with the wasm embind build)
#include "ifc_to_glb_stream.h"   // native OCC-free IFC->GLB core (IfcResolver)
#include "step_to_mesh_stream.h" // threaded OCC-free STEP->STL/OBJ core (parallel, baked, streaming)
#include "ifc_emit.h"            // native IFC4 advanced-B-rep emitter (Phase 1, native STEP->IFC writer)
#include "ifc_member_emit.h"     // structural members (IfcBeam/IfcPlate + axis, profile, cuts, psets)
#include "ifc_product_emit.h"    // the full model writer (any class, spatial structure, groups, relations)
#include "step_emit.h"           // native AP242 STEP advanced-B-rep emitter (native STEP->STEP writer)
#include "brep_file_convert.h"   // shared STEP<->IFC file writers (also compiled into the wasm writer)
#include "step_to_step.h"        // STEP->STEP file writer (parallel, streaming)
#include "ifc_reader.h"          // native IFC advanced-B-rep reader -> ng:: (native IFC->STEP path)
#include "edge_record.h"         // the length each kind of edge record has to have, checked before it is read
#include "face_decompose.h"      // any face -> surface + ordered wires of 3D curves and pcurves

#ifndef __EMSCRIPTEN__
#include "../diff/glb_diff_native.h" // GLB model-diff core (summary match + removed overlay); file/mmap-based, native-only
#endif
#include "../geom/neutral/ngeom_tessellate.h"
#include "../geom/neutral/ngeom_meshopt.h"
#include "../cadit/step/file_places.h"
#include "../cadit/step/step_reader.h"
#include "../cadit/step/step_shape_list.h"
#include "../cadit/step/step_shape_solids.h"
#include "../cadit/step/step_whole_file.h"
#include "../kernel/combine.h"
#include "../kernel/occt/handle.h"
#include "../occt_compat.h"
#include "sweep_cut.h"          // conformal general fuse of bodies + cut tools, for hex-sweep partitioning
#include "split_plates.h"       // batch per-plate split (threaded natively)
#include "plate_core.h"         // per-plate partition state: cells, face adjacency, checked splits
#include "replace_face_plane.h" // move planar faces onto exact planes, re-intersecting the neighbours
#include "cell_topology.h"      // batched shared-topology extraction and point-in-solid classification
#include "seed_balance.h"       // OCC-free sweep seed balancing and batched segment-vertex incidence
#include "mesh_kernels.h"       // OCC-free mesh skin extraction, Laplace solver, and 2D cap repair

#include <nanobind/ndarray.h>
#include <nanobind/stl/array.h>
#include <nanobind/stl/optional.h>
#include <nanobind/stl/pair.h>
#include <nanobind/stl/string.h>
#include <nanobind/stl/tuple.h>
#include <nanobind/stl/vector.h>
#include <algorithm>
#include <array>
#include <atomic>
#include <condition_variable>
#include <functional>
#include <map>
#include <chrono>
#include <cmath>
#include <set>
#include <limits>
#include <cstdint>
#include <deque>
#include <mutex>
#include <tuple>
#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <optional>
#include <random>
#include <sstream>
#include <stdexcept>
#include <string>
#include <thread>
#include <utility>
#include <vector>

#include "posix_compat.h"
#include "mem_trim.h"
#include "mem_tune.h"
#include "effective_concurrency.h"
#include "scope_guards.h"
#include "worker_pool.h"
#include "faceted_solid.h"
#include "edge_analysis.h" // per-edge geometric validity (gaps, duplicates, back-tracks, open shells)

#include <Bnd_Box.hxx>
#include <Bnd_OBB.hxx>
#include <BRepBndLib.hxx>
#include <BRep_Tool.hxx>
#include <BRepAdaptor_Curve.hxx>
#include <BRepAdaptor_Surface.hxx>
#include <BOPAlgo_Builder.hxx>
#include <BOPAlgo_CellsBuilder.hxx>
#include <BOPAlgo_GlueEnum.hxx>
#include <BOPAlgo_MakerVolume.hxx>
#include <BRep_Builder.hxx>
#include <BRepAlgoAPI_Common.hxx>
#include <BRepAlgoAPI_Cut.hxx>
#include <BRepAlgoAPI_Fuse.hxx>
#include <BRepBuilderAPI_MakeEdge.hxx>
#include <BRepBuilderAPI_MakeFace.hxx>
#include <BRepBuilderAPI_MakePolygon.hxx>
#include <BRepBuilderAPI_MakeWire.hxx>
#include <BRepBuilderAPI_Sewing.hxx>
#include <BRepBuilderAPI_Transform.hxx>
#include <BRepBuilderAPI_TransitionMode.hxx>
#include <BRepCheck_Analyzer.hxx>
#include <BRepClass3d_SolidClassifier.hxx>
#include <BRepExtrema_DistShapeShape.hxx>
#include <BRepOffsetAPI_MakePipeShell.hxx>
#include <BRepOffsetAPI_ThruSections.hxx>
#include <BRepGProp.hxx>
#include <BRepMesh_IncrementalMesh.hxx>
#include <ShapeFix_Face.hxx>
#include <ShapeFix_Shape.hxx>
#include <GeomAPI_PointsToBSplineSurface.hxx>
#include <GeomAPI_ProjectPointOnSurf.hxx>
#include <Geom2dAPI_ProjectPointOnCurve.hxx>
#include <Geom_BSplineCurve.hxx>
#include <Geom_BSplineSurface.hxx>
#include <Geom_SurfaceOfRevolution.hxx>
#include <Geom_SurfaceOfLinearExtrusion.hxx>
#include <Geom_RectangularTrimmedSurface.hxx>
#include <Geom_Line.hxx>
#include <Geom_Circle.hxx>
#include <Geom_TrimmedCurve.hxx>
#include <Geom_ConicalSurface.hxx>
#include <Geom_CylindricalSurface.hxx>
#include <Geom_ToroidalSurface.hxx>
#include <Geom_Surface.hxx>
#include <Geom_Plane.hxx>
#include <GeomLib_IsPlanarSurface.hxx>
#include <Geom2d_BSplineCurve.hxx>
#include <Geom2d_Curve.hxx>
#include <Geom2d_TrimmedCurve.hxx>
#include <Geom2dConvert.hxx>
#include <Standard_Failure.hxx>
#include <GeomLProp_SLProps.hxx>
#include <gp_Elips.hxx>
#include <gp_Pnt2d.hxx>
#include <TColgp_Array1OfPnt.hxx>
#include <TColgp_Array1OfPnt2d.hxx>
#include <BRepLib.hxx>
#include <BRepOffsetAPI_MakeFilling.hxx>
#include <GeomAbs_Shape.hxx>
#include <Standard_Type.hxx>
#include <TopAbs_ShapeEnum.hxx>
#include <TColgp_Array2OfPnt.hxx>
#include <TColStd_Array1OfReal.hxx>
#include <TColStd_Array1OfInteger.hxx>
#include <TColStd_Array2OfReal.hxx>
#include <BRepPrimAPI_MakeBox.hxx>
#include <BRepPrimAPI_MakeCone.hxx>
#include <BRepPrimAPI_MakeTorus.hxx>
#include <BRepPrimAPI_MakeCylinder.hxx>
#include <BRepPrimAPI_MakeHalfSpace.hxx>
#include <BRepPrimAPI_MakePrism.hxx>
#include <BRepPrimAPI_MakeRevol.hxx>
#include <BRepPrimAPI_MakeSphere.hxx>
#include <BRepTools.hxx>
#include <BRepTools_ShapeSet.hxx>
#include <BRepTools_WireExplorer.hxx>
#include <GC_MakeArcOfCircle.hxx>
#include <GCPnts_UniformDeflection.hxx>
#include <GProp_GProps.hxx>
#include <GeomAbs_CurveType.hxx>
#include <GeomAbs_SurfaceType.hxx>
#include <IFSelect_ReturnStatus.hxx>
#include <Message_ProgressRange.hxx>
#include <Poly_Triangulation.hxx>
#include <RWGltf_CafWriter.hxx>
#include <RWGltf_WriterTrsfFormat.hxx>
#include <RWMesh_CoordinateSystem.hxx>
#include <ShapeUpgrade_UnifySameDomain.hxx>
#include <STEPControl_Reader.hxx>
#include <TColStd_IndexedDataMapOfStringString.hxx>
#include <TCollection_AsciiString.hxx>
#include <TCollection_ExtendedString.hxx>
#include <TDocStd_Document.hxx>
#include <TopAbs_State.hxx>
#include <TopExp.hxx>
#include <TopExp_Explorer.hxx>
#include <TopLoc_Location.hxx>
#include <TopTools_IndexedDataMapOfShapeListOfShape.hxx>
#include <TopTools_IndexedMapOfShape.hxx>
#include <TopTools_ListOfShape.hxx>
#include <TopoDS.hxx>
#include <TopoDS_Iterator.hxx>
#include <TopoDS_Compound.hxx>
#include <TopoDS_Edge.hxx>
#include <TopoDS_Face.hxx>
#include <TopoDS_Vertex.hxx>
#include <TopoDS_Wire.hxx>
#include <XCAFDoc_DocumentTool.hxx>
#include <XCAFDoc_ShapeTool.hxx>
#include <XCAFDoc_ColorTool.hxx>
#include <XCAFDoc_ColorType.hxx>
#include <STEPCAFControl_Reader.hxx>
#include <Interface_Static.hxx>
#include <TDataStd_Name.hxx>
#include <TDF_LabelSequence.hxx>
#include <Quantity_Color.hxx>
#include <gp_Ax2.hxx>
#include <gp_Ax3.hxx>
#include <gp_Circ.hxx>
#include <gp_Dir.hxx>
#include <gp_Pln.hxx>
#include <gp_Pnt.hxx>
#include <gp_Trsf.hxx>
#include <gp_Vec.hxx>

namespace {

// ----------------------------------------------------------------------------
// Result structs for face_to_advanced_face (the OCC face → AdvancedFace
// decomposer). Plain data, bound read-only to Python; adapy reassembles them
// into ada.geom AdvancedFace / BSplineSurfaceWithKnots / Pcurve2dBSpline.
// ----------------------------------------------------------------------------

struct PcurveData {
    bool has_pcurve = false; // false → no UV curve recoverable
    int degree = 0;
    std::vector<std::array<double, 2>> control_points; // 2D UV poles
    std::vector<double> knots;
    std::vector<int> multiplicities;
    std::vector<double> weights; // empty → non-rational
    bool closed = false;
    std::array<double, 3> start{}; // 3D edge endpoints
    std::array<double, 3> end{};
};

struct AdvancedFaceData {
    int u_degree = 0, v_degree = 0;
    std::vector<std::vector<std::array<double, 3>>> poles; // [n_u][n_v]
    std::vector<double> u_knots, v_knots;
    std::vector<int> u_multiplicities, v_multiplicities;
    std::vector<std::vector<double>> weights; // [n_u][n_v], empty → non-rational
    bool u_closed = false, v_closed = false;
    std::vector<std::vector<PcurveData>> bounds; // [wire][edge]
};

// One shape extracted from a STEP OCAF document, with its label name + color.
struct StepShapeData {
    ShapeHandle shape;
    std::string name;
    std::array<double, 3> color{0.5, 0.5, 0.5};
    bool has_color = false;
    std::string made_by = "occt"; // the reader that made the shape: "occt" or "native"
    std::string reason;           // why it wasn't the native one
};

// ----------------------------------------------------------------------------
// Result structs for imprint_planar_faces (the General-Fuse planar imprint).
// Plain data, bound read-only; adapy turns them into ACIS SAT topology for the
// Genie exporter. Mirrors ada.cad.PlanarImprint / ImprintedEdge / ImprintedFace.
// ----------------------------------------------------------------------------

// A straight edge, as indices into ImprintResult::vertices.
struct ImprintedEdge {
    int start = 0;
    int end = 0;
};

struct ImprintedFace {
    std::array<double, 3> origin{};
    std::array<double, 3> normal{};
    std::array<double, 3> ref_direction{};
    // loops[0] is the outer boundary, the rest are holes. Each entry is an
    // (edge index, forward) pair; forward=false means the loop runs that edge
    // from its `end` vertex to its `start`. Every loop winds counter-clockwise
    // about `normal`.
    std::vector<std::vector<std::pair<int, bool>>> loops;
};

struct ImprintResult {
    std::vector<std::array<double, 3>> vertices;
    std::vector<ImprintedEdge> edges;
    std::vector<ImprintedFace> faces;
    // sources[i] = the faces the i-th input outline became.
    std::vector<std::vector<int>> sources;
    // curve_sources[i] = the edges the i-th imprint curve became.
    std::vector<std::vector<int>> curve_sources;
    // Edges that bound no face (an imprint curve with no face under it). Still
    // reported, and still reachable via curve_sources: a consumer needs geometry
    // for them, carried as wire bodies rather than face boundaries.
    std::vector<int> free_edges;
};

// `shape`, for a function (`what`) that needs one. A handle can be empty: OCCT returns a null shape where a
// boolean has no result, such as a solid minus a face. Asking a null shape for its type reads through a null
// pointer. `index` is the position of the shape when the function takes a list.
const TopoDS_Shape &require_shape(const TopoDS_Shape &shape, const char *what,
                                  std::optional<size_t> index = std::nullopt) {
    if (shape.IsNull())
        throw std::runtime_error(std::string(what) + ": ShapeHandle is null" +
                                 (index ? " at index " + std::to_string(*index) : std::string()));
    return shape;
}

// ----------------------------------------------------------------------------
// Primitive factories — single OCCT-backed code path on native + wasm
// ----------------------------------------------------------------------------

ShapeHandle make_box_impl(float dx, float dy, float dz) {
    const gp_Pnt corner(-dx * 0.5, -dy * 0.5, -dz * 0.5);
    return ShapeHandle(BRepPrimAPI_MakeBox(corner, dx, dy, dz).Shape());
}

ShapeHandle make_cylinder_impl(float radius, float height) {
    return ShapeHandle(BRepPrimAPI_MakeCylinder(radius, height).Shape());
}

ShapeHandle make_sphere_impl(float radius) {
    return ShapeHandle(BRepPrimAPI_MakeSphere(radius).Shape());
}

// ----------------------------------------------------------------------------
// tessellate
// ----------------------------------------------------------------------------

// Mesh a single shape and APPEND its triangles into the shared buffers,
// offsetting triangle indices by the current vertex base. Shared by the single
// tessellate (one shape) and the batch path (many shapes into one mesh).
static void append_shape_triangles(const TopoDS_Shape &shape_in, double linear_deflection,
                                   std::vector<float> &positions, std::vector<uint32_t> &indices) {
    TopoDS_Shape shape = shape_in;
    // Auto deflection: a fraction of the bbox diagonal keeps tessellation tight
    // on small shapes without exploding triangle counts on large ones.
    if (linear_deflection <= 0.0) {
        Bnd_Box bb;
        BRepBndLib::Add(shape, bb);
        Standard_Real xmin, ymin, zmin, xmax, ymax, zmax;
        bb.Get(xmin, ymin, zmin, xmax, ymax, zmax);
        const double dx = xmax - xmin;
        const double dy = ymax - ymin;
        const double dz = zmax - zmin;
        linear_deflection = std::sqrt(dx * dx + dy * dy + dz * dz) * 0.05;
    }
    // Angular deflection 0.2 rad (~11.5deg), not OCC's loose 0.5 default: a large-radius
    // arc (e.g. a curved beam swept on a 7 m radius) otherwise facets into a handful of
    // segments — the linear deflection alone can't keep it smooth because the sag tolerance
    // scales with radius. Caps the segment span so revolves/pipes/quadrics read as curved.
    BRepMesh_IncrementalMesh(shape, linear_deflection, /*relative=*/Standard_False,
                             /*angular=*/0.2, /*parallel=*/Standard_True);

    // BRepMesh grids nothing when a face is missing its 2D p-curves (the parametric
    // representation it triangulates against) — common for imported B-reps: a bspline/NURBS
    // face trimmed by 3D-only boundary curves (IfcPolyline pcurves, IfcIntersectionCurve).
    // The face is valid (exports to STEP) but renders empty. ShapeFix builds the missing
    // p-curves; retry the mesh once. Only fires when the first pass produced no triangles,
    // so there is no happy-path cost. Mirrors OccBackend's tessellate ShapeFix retry.
    {
        bool any_tris = false;
        for (TopExp_Explorer e(shape, TopAbs_FACE); e.More() && !any_tris; e.Next()) {
            TopLoc_Location l;
            const Handle(Poly_Triangulation) t = BRep_Tool::Triangulation(TopoDS::Face(e.Current()), l);
            if (!t.IsNull() && t->NbTriangles() > 0)
                any_tris = true;
        }
        if (!any_tris) {
            ShapeFix_Shape sf(shape);
            sf.Perform();
            const TopoDS_Shape fixed = sf.Shape();
            if (!fixed.IsNull()) {
                shape = fixed;
                BRepMesh_IncrementalMesh(shape, linear_deflection, /*relative=*/Standard_False,
                                         /*angular=*/0.2, /*parallel=*/Standard_True);
            }
        }
    }

    // Pre-count this shape's nodes/triangles and grow the shared buffers once.
    // Appending without reserve reallocates repeatedly as the mesh grows — the
    // dominant allocation cost. The triangulation was already computed above, so
    // this extra face pass is cheap.
    size_t n_nodes = 0, n_tris = 0;
    for (TopExp_Explorer exp(shape, TopAbs_FACE); exp.More(); exp.Next()) {
        TopLoc_Location loc;
        const Handle(Poly_Triangulation) tri = BRep_Tool::Triangulation(TopoDS::Face(exp.Current()), loc);
        if (tri.IsNull())
            continue;
        n_nodes += static_cast<size_t>(tri->NbNodes());
        n_tris += static_cast<size_t>(tri->NbTriangles());
    }
    positions.reserve(positions.size() + n_nodes * 3);
    indices.reserve(indices.size() + n_tris * 3);

    for (TopExp_Explorer exp(shape, TopAbs_FACE); exp.More(); exp.Next()) {
        const TopoDS_Face face = TopoDS::Face(exp.Current());
        TopLoc_Location loc;
        const Handle(Poly_Triangulation) tri = BRep_Tool::Triangulation(face, loc);
        if (tri.IsNull())
            continue;

        const uint32_t base = static_cast<uint32_t>(positions.size() / 3);
        const gp_Trsf trsf = loc.Transformation();
        for (Standard_Integer i = 1; i <= tri->NbNodes(); ++i) {
            const gp_Pnt p = tri->Node(i).Transformed(trsf);
            positions.push_back(static_cast<float>(p.X()));
            positions.push_back(static_cast<float>(p.Y()));
            positions.push_back(static_cast<float>(p.Z()));
        }
        // Honor face orientation: OCCT stores each face's triangle nodes wound
        // for the FORWARD surface. A TopAbs_REVERSED face (common in solids,
        // where the surface normal opposes the outward solid normal) needs its
        // winding flipped so the emitted triangles face outward. Without this,
        // reversed faces tessellate with inward normals — e.g. swept/pipe
        // solids come out with a net-negative mesh volume.
        const bool reversed = (face.Orientation() == TopAbs_REVERSED);
        for (Standard_Integer i = 1; i <= tri->NbTriangles(); ++i) {
            Standard_Integer n1, n2, n3;
            tri->Triangle(i).Get(n1, n2, n3);
            if (reversed)
                std::swap(n2, n3);
            indices.push_back(base + static_cast<uint32_t>(n1 - 1));
            indices.push_back(base + static_cast<uint32_t>(n2 - 1));
            indices.push_back(base + static_cast<uint32_t>(n3 - 1));
        }
    }
}

Mesh tessellate_impl(const ShapeHandle &sh, double linear_deflection) {
    const TopoDS_Shape &shape = require_shape(sh.topods(), "tessellate");
    std::vector<float> positions;
    std::vector<uint32_t> indices;
    append_shape_triangles(shape, linear_deflection, positions, indices);
    return Mesh(0, std::move(positions), std::move(indices));
}

// Batch: tessellate many shapes into ONE combined mesh in a single Python->C++
// call, demarcated by a GroupReference per input shape (node_id = shape index,
// start/length = the triangle-index range in the shared buffer). This amortizes
// the per-call boundary + Python-loop + object-wrapping cost across all shapes,
// and yields a single zero-copy NumPy buffer ready for one GLB scene. Null
// shapes are recorded as empty (zero-length) groups so the result stays aligned
// with the input list by index.
Mesh tessellate_batch_impl(const std::vector<ShapeHandle> &shapes, double linear_deflection) {
    std::vector<float> positions;
    std::vector<uint32_t> indices;
    std::vector<GroupReference> groups;
    groups.reserve(shapes.size());
    for (size_t i = 0; i < shapes.size(); ++i) {
        const uint32_t start = static_cast<uint32_t>(indices.size());
        const uint32_t vstart = static_cast<uint32_t>(positions.size() / 3);
        const TopoDS_Shape &shape = shapes[i].topods();
        if (!shape.IsNull()) {
            append_shape_triangles(shape, linear_deflection, positions, indices);
        }
        const uint32_t length = static_cast<uint32_t>(indices.size()) - start;
        const uint32_t vlength = static_cast<uint32_t>(positions.size() / 3) - vstart;
        groups.emplace_back(static_cast<int>(i), static_cast<int>(start), static_cast<int>(length),
                            static_cast<int>(vstart), static_cast<int>(vlength));
    }
    Mesh mesh(0, std::move(positions), std::move(indices));
    mesh.group_reference = std::move(groups);
    return mesh;
}

// Convenience: build a primitive box and tessellate it in one call. Same logic
// as make_box() + tessellate(), kept as a single entry point for callers that
// don't need the intermediate handle.
Mesh tessellate_box_impl(float dx, float dy, float dz) {
    return tessellate_impl(make_box_impl(dx, dy, dz), -1.0);
}

// Decode an NGEOM stream buffer (adapy ada.geom serialized per the neutral schema) and
// tessellate every instance through the chosen pipeline into ONE combined Mesh, with a
// GroupReference per root (node_id = root index in serialization order; adapy maps it back
// to its own instance id). pipeline: "libtess2" (OCC-free neutral path) | "occ" | "cgal"
// | "hybrid" (ifcopenshell taxonomy kernels). angular is in DEGREES.
Mesh tessellate_stream_impl(nb::object buffer, const std::string &pipeline, double deflection, double angular_deg,
                            nb::dict settings, int threads, double model_scale) {
    using namespace adacpp::ngeom;
    // Accept any buffer-protocol object (bytes, memoryview, the capsule-owned numpy
    // arrays StepNgeomStream/IfcNgeomStream yield) so a lazy ShapeStore blob reaches
    // the kernel with zero copies end-to-end.
    Py_buffer view{};
    if (PyObject_GetBuffer(buffer.ptr(), &view, PyBUF_SIMPLE) != 0) {
        PyErr_Clear();
        return Mesh(0, {}, {}); // not a buffer -> empty mesh
    }
    NgeomDoc doc;
    try {
        doc = decode(static_cast<const uint8_t *>(view.buf), (size_t) view.len);
    } catch (const std::exception &e) {
        PyBuffer_Release(&view);
        // Callers count on the empty mesh; the reason tells it from an empty model.
        std::fprintf(stderr, "[NGEOM-REFUSED] tessellate_stream returns an empty mesh: %s\n", e.what());
        return Mesh(0, {}, {});
    }
    PyBuffer_Release(&view); // decode copies what it keeps; the view is no longer needed

    // ifcopenshell ConversionSettings overrides (taxonomy paths only). Any
    // python scalar is stringified; the C++ side parses per the setting type.
    std::vector<std::pair<std::string, std::string>> overrides;
    for (auto item : settings) {
        overrides.emplace_back(nb::cast<std::string>(item.first), nb::cast<std::string>(nb::str(item.second)));
    }

    // Route via the track vocabulary (ngeom_tess_track.h) rather than a raw string compare. The old
    // code sent anything that wasn't "libtess2" to the taxonomy branch and then split it on '-',
    // which silently misrouted every NGEOM track added since: "cdt" became taxonomy("cdt"), and
    // a dash-split sent "hybrid-cdt" to taxonomy("cdt"). Wrong geometry, not an error. parse_track
    // also rejects
    // an unknown name outright instead of guessing.
    auto track = parse_track(pipeline);
    if (!track)
        throw std::invalid_argument("unknown tessellation track: '" + pipeline + "' (see tess_tracks())");
    TessMesh tm;
    if (*track == TessTrack::Libtess2 || *track == TessTrack::Cdt) {
        TessParams tp;
        tp.track = *track;
        tp.deflection = deflection;
        tp.max_angle = angular_deg * 3.14159265358979323846 / 180.0;
        tp.threads = threads;         // >1 => parallelise a root's faces (opt-in; default serial)
        tp.model_scale = model_scale; // >0 => adaptive per-surface density (0 => fixed max_angle)
        // Libtess2 sub-option env knob (mirrors stream_step_to_glb): route shared near-full-patch
        // faces (thickened-shell caps/walls) through the boundary-first CDT so their seams weld.
        if (const char *e = std::getenv("ADA_TESS_WT_CDT_FULL_PATCH"))
            tp.libtess2.cdt_full_patch = std::atoi(e) != 0;
        tm = tessellate_doc(doc, tp);
    } else {
        // ifcopenshell taxonomy kernels: occ | cgal | hybrid.
        tm = tessellate_via_taxonomy(doc, track_name(*track), deflection, angular_deg, overrides);
    }

    std::vector<GroupReference> groups;
    groups.reserve(tm.groups.size());
    for (size_t i = 0; i < tm.groups.size(); ++i) {
        const auto &g = tm.groups[i];
        groups.emplace_back((int) i, (int) g.first_index, (int) g.index_count, (int) g.first_vertex,
                            (int) g.vertex_count);
    }
    Mesh mesh(0, std::move(tm.positions), std::move(tm.indices), {}, std::move(tm.normals), tm.mesh_type);
    mesh.group_reference = std::move(groups);
    return mesh;
}

// Per-root metadata accompanying the NGEOM buffer from stream_step_to_ngeom: the data the
// from_step hydrate path needs that the geometry buffer does NOT carry (colour, assembly
// placement matrices, and the assembly path for the part hierarchy). Parallel to the buffer's
// roots (same order).
struct StepRootMeta {
    std::string id;
    std::string guid; // IFC GlobalId (IfcNgeomStream); empty on the STEP path
    bool has_color = false;
    std::array<float, 4> color{0.5f, 0.5f, 0.5f, 1.0f};
    std::vector<std::array<float, 16>> transforms;                        // per-instance world matrices
    std::vector<std::vector<std::pair<int, std::string>>> instance_paths; // per-instance (rep_id, name) levels
};

// Hand a just-encoded NGEOM buffer to Python WITHOUT the nb::bytes memcpy: move the vector to the
// heap and expose it as a capsule-owned read-only numpy uint8 array. The consumer (adapy's lazy
// ShapeStore) retains the arriving object as-is, so the buffer is allocated exactly once.
static nb::object ngeom_buffer_to_ndarray(std::vector<uint8_t> &&buf) {
    auto *heap = new std::vector<uint8_t>(std::move(buf));
    // The encoder's growth-doubling leaves real capacity slack (~20% across the crane's
    // 7291 blobs); the consumer retains these long-term, so trade one bounded realloc
    // now for an exact-size resident buffer. Still ahead of nb::bytes: no slack case
    // reallocates nothing, and the vector+copy never coexist with a PyBytes duplicate.
    heap->shrink_to_fit();
    nb::capsule owner(heap, [](void *p) noexcept { delete static_cast<std::vector<uint8_t> *>(p); });
    size_t shape[1] = {heap->size()};
    return nb::cast(nb::ndarray<nb::numpy, const uint8_t, nb::ndim<1>>(heap->data(), 1, shape, owner));
}

// Native STEP -> NGEOM buffer + per-root metadata. Reads the .stp with the native C++ reader,
// re-encodes the resolved neutral records to one NGEOM buffer (decodable by the adapy Python
// deserializer into ada.geom.Geometry), and returns the per-root colour / transforms / assembly
// paths alongside. The geometry sibling of stream_step_to_meshes for the from_step hydrate path.
std::pair<nb::bytes, std::vector<StepRootMeta>> stream_step_to_ngeom_impl(const std::string &path) {
    using namespace adacpp::ngeom;
    std::ifstream f(path, std::ios::binary);
    if (!f)
        return {nb::bytes("", 0), {}};
    std::stringstream ss;
    ss << f.rdbuf();
    std::string src = ss.str();

    std::vector<adacpp::step::Instance> store;
    NgeomDoc doc = adacpp::step::read_step_brep(src, store);
    std::vector<uint8_t> buf = encode(doc);

    std::vector<StepRootMeta> metas;
    metas.reserve(doc.roots.size());
    for (const NgeomRoot &r : doc.roots) {
        StepRootMeta m;
        m.id = r.id;
        m.has_color = r.has_color;
        m.color = {r.cr, r.cg, r.cb, r.ca};
        m.transforms = r.transforms;
        m.instance_paths = r.instance_paths;
        metas.push_back(std::move(m));
    }
    return {nb::bytes(reinterpret_cast<const char *>(buf.data()), buf.size()), std::move(metas)};
}

// Debug/parity hook: build the offset index both ways (mmap scan vs the wasm-safe pread scan) and
// report whether they are identical. Used to validate from_file_pread before it backs the wasm path.
nb::dict step_index_parity_impl(const std::string &path) {
    auto a = adacpp::step::StreamIndex::from_file(path);
    auto b = adacpp::step::StreamIndex::from_file_pread(path);
    nb::dict d;
    d["n_mmap"] = (long) a.ids.size();
    d["n_pread"] = (long) b.ids.size();
    d["ids_match"] = (a.ids == b.ids);
    d["offs_match"] = (a.offs == b.offs);
    d["roots_match"] = (a.lists.roots == b.lists.roots);
    d["units_match"] = (a.lists.units == b.lists.units);
    d["styled_match"] = (a.lists.styled == b.lists.styled);
    d["absr_match"] = (a.lists.absr == b.lists.absr);
    d["srr_match"] = (a.lists.srr == b.lists.srr);
    d["cdsr_match"] = (a.lists.cdsr == b.lists.cdsr);
    d["sdr_match"] = (a.lists.sdr == b.lists.sdr);
    return d;
}

// Parity hook: the entries of read_step_shapes as our own reader lists them, without their shapes. Each is (name,
// linear colour or None, ids of its bodies or of the one sub-shape, column-major matrix from the numbers of its records
// to the file's unit, whether it is a sub-shape), after the metres of that unit and why the list wasn't taken, if so.
nb::tuple step_shape_list_impl(nb::bytes data) {
    const adacpp::step::StreamIndex idx(std::string_view(data.c_str(), data.size()));
    adacpp::step::Resolver r(idx);
    const adacpp::step::ShapeList list = adacpp::step::shape_list(idx, r);
    nb::list out;
    for (const auto &use : list.uses) {
        const auto &part = list.parts[use.part];
        adacpp::step::Mat4 to_file = use.placement;
        for (const int k : {0, 1, 2, 4, 5, 6, 8, 9, 10})
            to_file[k] *= part.scale;
        out.append(nb::make_tuple(part.name, part.colour, part.bodies, to_file, false));
        for (const auto &sub : part.subs)
            out.append(nb::make_tuple("", sub.colour, std::vector<long>{sub.id}, to_file, true));
    }
    return nb::make_tuple(list.metres, list.not_taken, out);
}

// Streaming NGEOM emitter for the from_step hydrate path: resolve + encode ONE solid per __next__,
// freeing each solid's working set after — so memory stays at the offset index (~12 B/instance) plus
// a single solid, NOT the whole parsed model (stream_step_to_ngeom full-parses + OOMs on large files).
// Python-iterable: each item is (one-root NGEOM buffer, StepRootMeta). The index + resolver live on the
// heap so the resolver's index pointer stays valid even if Python moves the object.
class StepNgeomStream {
public:
    explicit StepNgeomStream(const std::string &path) : prof_("step_ngeom_stream") {
        idx_ = std::make_unique<adacpp::step::StreamIndex>(adacpp::step::StreamIndex::from_file(path));
        prof_.phase("scan_index");
        r_ = std::make_unique<adacpp::step::Resolver>(*idx_);
        r_->build_metadata(idx_->lists);
        // Single-threaded per-solid streaming → safe to bound parse_cache_ on giant shells (the
        // 67 MB single solid in 469826); the multi-threaded mesh/glb path must NOT (race on re-parse).
        r_->enable_parse_cache_bounding();
        prof_.phase("metadata");
    }
    ~StepNgeomStream() {
        // The iterate phase spans the whole consumption window (incl. the Python
        // consumer's time between __next__ calls); resolve_encode_ms is the pure
        // C++ share, so the gap between them is the consumer's own cost.
        if (prof_.on()) {
            prof_.phase("iterate(incl_consumer)");
            prof_.note("resolve_encode_ms", work_ms_);
        }
    }
    size_t cache_buckets() const {
        return r_->geom_cache_buckets();
    }
    nb::tuple next() {
        using namespace adacpp::ngeom;
        // Zero cost when profiling is off: one bool test, no clock reads.
        const bool on = prof_.on();
        auto t0 = on ? std::chrono::steady_clock::now() : std::chrono::steady_clock::time_point{};
        auto charge = [&] {
            if (on)
                work_ms_ += std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
        };
        const auto &roots = idx_->lists.roots;
        while (cursor_ < roots.size()) {
            const long id = roots[cursor_++];
            NgeomRoot root = r_->resolve_root(id);
            const bool left_out = circular_.add(id, *r_);
            if (left_out || root.id.empty()) {
                r_->clear_geom_cache();
                continue;
            }
            prof_.solid(root.faces.size());
            StepRootMeta m;
            m.id = root.id;
            m.has_color = root.has_color;
            m.color = {root.cr, root.cg, root.cb, root.ca};
            m.transforms = root.transforms;
            m.instance_paths = root.instance_paths;
            NgeomDoc one;
            one.roots.push_back(std::move(root));
            std::vector<uint8_t> buf = encode(one);
            r_->clear_geom_cache();
            nb::tuple out = nb::make_tuple(ngeom_buffer_to_ndarray(std::move(buf)), std::move(m));
            charge();
            return out;
        }
        circular_.report("the NGEOM stream", roots.size());
        charge();
        PyErr_SetNone(PyExc_StopIteration);
        throw nb::python_error();
    }

private:
    adacpp::prof::StepProfiler prof_; // declared first → destroyed last (summary sees the notes)
    double work_ms_ = 0;
    std::unique_ptr<adacpp::step::StreamIndex> idx_;
    std::unique_ptr<adacpp::step::Resolver> r_;
    adacpp::step::CircularSolids circular_;
    size_t cursor_ = 0;
};

// Streaming per-product IFC -> NGEOM: the IFC sibling of StepNgeomStream, built on the dep-free
// IfcResolver (no ifcopenshell, no OCC). One product is resolved + encoded per __next__ and the
// resolver's statement cache is cleared between products, so memory stays at the offset index plus
// a single product. Yields (one-root NGEOM buffer, StepRootMeta) with meta.guid = the product's
// IFC GlobalId. Geometry is in FILE units — apply .unit_scale (metres per unit) on the consumer
// side. Products the analytic resolver can't represent (tessellated face sets, mixed multi-solid
// reps) are skipped and counted in .products_skipped so the consumer can fall back per-file.
// meta now carries colour (IfcStyledItem -> IfcColourRgb) + the spatial-structure path
// (IfcRelContainedInSpatialStructure + IfcRelAggregates walk -> instance_paths), alongside
// geometry/guid/name/placement — so a native reader gets the full tree + colours.
// What an IFC says its products ARE -- one pass, no tessellation (see ifc_reader's MemberInfo).
//
// Separate from IfcNgeomStream on purpose: that one exists to produce geometry and pays for it,
// while a clash check, a take-off or a tree walk wants the member facts and no triangles. Reading
// them here costs the handful of entities that state them, which is what makes the same answer
// affordable in the browser (the wasm build) as on a worker.
// Beam-to-beam joint finding for adapy. Takes the members as plain tuples rather than reading a
// file, because adapy has them already and from sources this module cannot read (Sesam XML, a FEM,
// a compiled procedural model) -- the geometry is the same question whatever produced it.
static nb::list find_beam_joints_py(const nb::sequence &members, double out_of_plane_tol, double point_tol) {
    // The `n` items of any sequence (tuple, list, numpy row).
    auto items = [](nb::handle h, Py_ssize_t n, const std::string &what, const char *expected) {
        const Py_ssize_t size = PySequence_Check(h.ptr()) ? PySequence_Size(h.ptr()) : -1;
        if (size != n) {
            PyErr_Clear(); // a 0-d array is a sequence whose length raises
            throw std::invalid_argument(what +
                                        (size < 0 ? " is not a sequence" : " has length " + std::to_string(size)) +
                                        ", expected " + expected);
        }
        std::vector<nb::object> out;
        for (Py_ssize_t k = 0; k < n; ++k) {
            out.push_back(nb::steal(PySequence_GetItem(h.ptr(), k)));
            if (!out.back().is_valid())
                throw nb::python_error();
        }
        return out;
    };
    auto number = [](const nb::object &o, const std::string &what) {
        double v = 0.0;
        if (!nb::try_cast<double>(o, v))
            throw std::invalid_argument(what + " is not a number");
        return v;
    };
    auto text = [](const nb::object &o, const std::string &what) {
        std::string v;
        if (!nb::try_cast<std::string>(o, v))
            throw std::invalid_argument(what + " is not a string");
        return v;
    };
    auto point = [&](const nb::object &o, const std::string &what) {
        const std::vector<nb::object> xyz = items(o, 3, what, "3 (x, y, z)");
        return std::array<double, 3>{number(xyz[0], what + "[0]"), number(xyz[1], what + "[1]"),
                                     number(xyz[2], what + "[2]")};
    };
    std::vector<adacpp::clash::Member> ms;
    for (nb::handle h : members) {
        const std::string what = "member " + std::to_string(ms.size());
        const std::vector<nb::object> row = items(h, 6, what, "6 (name, guid, p1, p2, reach, section)");
        adacpp::clash::Member m;
        m.name = text(row[0], what + ": name");
        m.guid = text(row[1], what + ": guid");
        m.p1 = point(row[2], what + ": p1");
        m.p2 = point(row[3], what + ": p2");
        m.reach = number(row[4], what + ": reach");
        m.section = text(row[5], what + ": section");
        ms.push_back(std::move(m));
    }
    const std::vector<adacpp::clash::Joint> joints = adacpp::clash::find_beam_joints(ms, out_of_plane_tol, point_tol);

    nb::list out;
    for (const adacpp::clash::Joint &j : joints) {
        nb::dict d;
        nb::list idx;
        for (size_t i : j.members)
            idx.append((long) i);
        d["members"] = idx;
        d["centre"] = nb::make_tuple(j.centre[0], j.centre[1], j.centre[2]);
        const bool has_angle = j.members.size() >= 2;
        const double angle = has_angle ? adacpp::clash::angle_between(ms[j.members[0]], ms[j.members[1]]) : 0.0;
        d["angle_deg"] = has_angle ? nb::cast(angle) : nb::none();
        d["type_key"] = adacpp::clash::type_key_for(ms, j.members, angle, has_angle);
        d["origin"] = j.origin;
        out.append(d);
    }
    return out;
}

class IfcMemberScan {
public:
    explicit IfcMemberScan(const std::string &path) {
        idx_ = std::make_unique<adacpp::step::StreamIndex>(adacpp::step::StreamIndex::from_file(path));
        r_ = std::make_unique<adacpp::ifc_read::IfcResolver>(*idx_);
        roots_ = r_->proxy_roots();
        unit_scale_ = r_->unit_scale();
    }
    double unit_scale() const {
        return unit_scale_;
    }
    long products_total() const {
        return (long) roots_.size();
    }
    // ONE product per call, like IfcNgeomStream. The reading was always bounded -- statements are
    // read through the offset index and the parse cache is dropped between products -- but a
    // method that returned every member at once made the CONSUMER hold the whole model anyway,
    // which on a plant is the cost this reader exists to avoid. `list(scan)` still materialises,
    // explicitly, when a caller wants that.
    nb::dict next() {
        if (cursor_ >= roots_.size()) {
            PyErr_SetNone(PyExc_StopIteration);
            throw nb::python_error();
        }
        long pid = roots_[cursor_++];
        adacpp::ifc_read::MemberInfo mi = r_->product_member(pid);
        r_->clear_cache(); // statement/surface caches don't grow across products
        nb::dict d;
        d["id"] = mi.id;
        d["guid"] = mi.guid;
        d["name"] = mi.name;
        d["ifc_class"] = mi.ifc_class;
        d["description"] = mi.description;
        d["object_type"] = mi.object_type;
        d["tag"] = mi.tag;
        d["profile_name"] = mi.profile_name;
        d["profile_type"] = mi.profile_type;
        d["depth"] = mi.depth;
        if (mi.has_axis) {
            d["p1"] = nb::make_tuple(mi.p1[0], mi.p1[1], mi.p1[2]);
            d["p2"] = nb::make_tuple(mi.p2[0], mi.p2[1], mi.p2[2]);
        } else {
            d["p1"] = nb::none();
            d["p2"] = nb::none();
        }
        nb::list pl;
        for (float v : mi.placement)
            pl.append(v);
        d["placement"] = pl;
        nb::list outline;
        for (const auto &pt : mi.outline)
            outline.append(nb::make_tuple(pt[0], pt[1]));
        d["outline"] = outline;
        d["material"] = mi.material;
        nb::dict mprops;
        for (const auto &kv : mi.material_props)
            mprops[kv.first.c_str()] = kv.second;
        for (const auto &kv : mi.material_text_props)
            mprops[kv.first.c_str()] = kv.second;
        d["material_props"] = mprops;
        if (mi.has_position) {
            d["origin"] = nb::make_tuple(mi.pos_origin[0], mi.pos_origin[1], mi.pos_origin[2]);
            d["normal"] = nb::make_tuple(mi.pos_axis[0], mi.pos_axis[1], mi.pos_axis[2]);
            d["xdir"] = nb::make_tuple(mi.pos_ref[0], mi.pos_ref[1], mi.pos_ref[2]);
        } else {
            d["origin"] = nb::none();
            d["normal"] = nb::none();
            d["xdir"] = nb::none();
        }
        d["unit_scale"] = unit_scale_;
        nb::list pld;
        for (double v : mi.placement_d)
            pld.append(v);
        d["placement_d"] = pld;
        d["extrude_dir"] = nb::make_tuple(mi.extrude_dir[0], mi.extrude_dir[1], mi.extrude_dir[2]);
        d["outer_curve"] = curve_obj(mi.outer_curve);
        nb::list inner;
        for (const auto &c : mi.inner_curves)
            inner.append(curve_obj(c));
        d["inner_curves"] = inner;
        nb::dict pp;
        for (const auto &kv : mi.profile_params)
            pp[kv.first.c_str()] = kv.second;
        d["profile_params"] = pp;
        d["profile_properties"] = sets_obj(mi.profile_properties);
        d["psets"] = sets_obj(mi.psets);
        nb::list cuts;
        for (const auto &c : mi.cuts) {
            nb::dict cd;
            cd["origin"] = nb::make_tuple(c.origin[0], c.origin[1], c.origin[2]);
            cd["normal"] = nb::make_tuple(c.normal[0], c.normal[1], c.normal[2]);
            cd["xdir"] = nb::make_tuple(c.xdir[0], c.xdir[1], c.xdir[2]);
            cd["agreement"] = c.agreement;
            cuts.append(cd);
        }
        d["cuts"] = cuts;
        return d;
    }

private:
    using MI = adacpp::ifc_read::MemberInfo;
    // A profile curve as {"kind", "dim", "points": [(x, y[, z])...], "segments": [("line"|"arc",
    // (i, ...)), ...] | None}; None when the profile has no curve this scan reads.
    static nb::object curve_obj(const MI::ProfileCurve &c) {
        if (c.kind.empty())
            return nb::none();
        nb::dict d;
        d["kind"] = c.kind;
        d["dim"] = c.dim;
        nb::list pts;
        for (const auto &p : c.points)
            pts.append(c.dim == 3 ? nb::make_tuple(p[0], p[1], p[2]) : nb::make_tuple(p[0], p[1]));
        d["points"] = pts;
        if (c.kind == "indexed" && c.has_segments) {
            nb::list segs;
            for (const auto &s : c.segments) {
                nb::list ix;
                for (int i : s.second)
                    ix.append(i);
                segs.append(nb::make_tuple(s.first ? "arc" : "line", nb::tuple(ix)));
            }
            d["segments"] = segs;
        } else {
            d["segments"] = nb::none();
        }
        return d;
    }
    static nb::object value_obj(const MI::PropValue &v) {
        using K = MI::PropValue::Kind;
        switch (v.kind) {
        case K::Real:
            return nb::cast(v.d);
        case K::Int:
            return nb::cast(v.i);
        case K::Bool:
            return nb::cast(v.b);
        case K::Text:
            return nb::cast(v.s);
        case K::List: {
            nb::list l;
            for (const auto &e : v.items)
                l.append(value_obj(e));
            return l;
        }
        default:
            return nb::none();
        }
    }
    // {set_name: {prop: value}}. A name stated twice keeps both sets' properties (the later wins a
    // clash), as one set under the name would be read.
    static nb::dict sets_obj(const std::vector<std::pair<std::string, MI::PropSet>> &sets) {
        nb::dict out;
        for (const auto &[name, props] : sets) {
            nb::dict d = out.contains(name.c_str()) ? nb::cast<nb::dict>(out[name.c_str()]) : nb::dict();
            for (const auto &[k, v] : props)
                d[k.c_str()] = value_obj(v);
            out[name.c_str()] = d;
        }
        return out;
    }

    std::unique_ptr<adacpp::step::StreamIndex> idx_;
    std::unique_ptr<adacpp::ifc_read::IfcResolver> r_;
    std::vector<long> roots_;
    size_t cursor_ = 0;
    double unit_scale_ = 1.0;
};

class IfcNgeomStream {
public:
    explicit IfcNgeomStream(const std::string &path) : prof_("ifc_ngeom_stream") {
        idx_ = std::make_unique<adacpp::step::StreamIndex>(adacpp::step::StreamIndex::from_file(path));
        prof_.phase("scan_index");
        r_ = std::make_unique<adacpp::ifc_read::IfcResolver>(*idx_);
        roots_ = r_->proxy_roots();
        unit_scale_ = r_->unit_scale();
        prof_.phase("metadata");
    }
    ~IfcNgeomStream() {
        if (prof_.on()) {
            prof_.phase("iterate(incl_consumer)");
            prof_.note("resolve_encode_ms", work_ms_);
            prof_.note("products_skipped", (double) skipped_);
        }
    }
    double unit_scale() const {
        return unit_scale_;
    }
    long products_total() const {
        return (long) roots_.size();
    }
    long products_skipped() const {
        return skipped_;
    }
    size_t cache_buckets() const {
        return r_->cache_buckets();
    }
    nb::tuple next() {
        using namespace adacpp::ngeom;
        // Zero cost when profiling is off: one bool test, no clock reads.
        const bool on = prof_.on();
        auto t0 = on ? std::chrono::steady_clock::now() : std::chrono::steady_clock::time_point{};
        auto charge = [&] {
            if (on)
                work_ms_ += std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
        };
        while (cursor_ < roots_.size()) {
            long pid = roots_[cursor_++];
            NgeomRoot root = r_->resolve_product(pid);
            std::string guid = r_->product_guid(pid);
            r_->clear_cache(); // bounded memory: statement/surface caches don't grow across products
            // The encoder now emits analytic solids (extrusion/revolve/boolean/sphere, tags 50-53)
            // in addition to face sets, so a procedural root carries real geometry. Only a root with
            // NO encodable geometry (empty faces + not one of those solids — e.g. an alignment sweep
            // or an unsupported product) still yields nothing; skip it for the kernel fallback.
            bool has_solid = root.extrusion || root.revolve || root.boolean || root.sphere || root.sweep ||
                             root.trimesh || !root.polylines.empty();
            if (root.faces.empty() && !has_solid) {
                // recognized_empty => a degenerate product we DID understand (zero-length curve marker);
                // don't count it as an unsupported skip (that would drive a wasted OCC fallback).
                if (!root.recognized_empty)
                    ++skipped_;
                continue;
            }
            prof_.solid(root.faces.size());
            StepRootMeta m;
            m.id = root.id;
            m.guid = std::move(guid);
            m.has_color = root.has_color;
            m.color = {root.cr, root.cg, root.cb, root.ca};
            m.transforms = root.transforms;
            m.instance_paths = root.instance_paths;
            NgeomDoc one;
            one.roots.push_back(std::move(root));
            std::vector<uint8_t> buf = encode(one);
            nb::tuple out = nb::make_tuple(ngeom_buffer_to_ndarray(std::move(buf)), std::move(m));
            charge();
            return out;
        }
        r_->report_dropped("the NGEOM stream", products_total());
        charge();
        PyErr_SetNone(PyExc_StopIteration);
        throw nb::python_error();
    }

private:
    adacpp::prof::StepProfiler prof_; // declared first → destroyed last (summary sees the notes)
    double work_ms_ = 0;
    std::unique_ptr<adacpp::step::StreamIndex> idx_;
    std::unique_ptr<adacpp::ifc_read::IfcResolver> r_;
    std::vector<long> roots_;
    double unit_scale_ = 1.0;
    long skipped_ = 0;
    size_t cursor_ = 0;
};

// Native STEP -> Mesh: stream the .stp with the native C++ reader (offset index + per-solid lazy
// resolve, no OCC/Python), tessellate each solid as it streams, and append into ONE combined Mesh
// with a GroupReference per root. Memory stays bounded on the parse side (the index + a single
// solid), unlike the naive full-parse. The fully-native counterpart of tessellate_stream.
Mesh stream_step_to_meshes_impl(const std::string &path, const std::string &pipeline, double deflection,
                                double angular_deg) {
    using namespace adacpp::ngeom;
    (void) pipeline; // only the OCC-free libtess2 kernel is wired for the native path
    adacpp::prof::StepProfiler prof("stream_step_to_meshes");

    std::ifstream f(path, std::ios::binary);
    if (!f)
        return Mesh(0, {}, {});
    std::stringstream ss;
    ss << f.rdbuf();
    std::string buf = ss.str();
    prof.phase("read_file");

    TessParams tp;
    tp.deflection = deflection;
    tp.max_angle = angular_deg * 3.14159265358979323846 / 180.0;

    Mesh out(0, {}, {});
    std::vector<GroupReference> groups;
    adacpp::step::stream_step(buf, [&](const NgeomRoot &root, double) {
        NgeomDoc one;
        one.roots.push_back(root); // shares geometry shared_ptrs
        TessMesh tm = tessellate_doc(one, tp);
        if (tm.indices.empty())
            return;
        prof.solid(tm.indices.size() / 3);
        uint32_t vstart = (uint32_t) (out.positions.size() / 3);
        uint32_t istart = (uint32_t) out.indices.size();
        out.positions.insert(out.positions.end(), tm.positions.begin(), tm.positions.end());
        out.normals.insert(out.normals.end(), tm.normals.begin(), tm.normals.end());
        for (uint32_t ix : tm.indices)
            out.indices.push_back(vstart + ix);
        groups.emplace_back((int) groups.size(), (int) istart, (int) tm.indices.size(), (int) vstart,
                            (int) (tm.positions.size() / 3));
    });
    prof.phase("stream(resolve+tess)");
    out.group_reference = std::move(groups);
    return out;
}

// The converters below report failure as a negative count; their bindings turn that into a
// RuntimeError that says why. The C++ core only says "failed", so the cause is worked out here from the
// arguments, most specific first.
[[noreturn]] static void throw_convert_failure(const char *verb, const std::string &in_path,
                                               const std::string &out_path, const std::string *pipeline = nullptr,
                                               bool subset = false) {
    namespace fs = std::filesystem;
    std::error_code ec;
    std::string why;
    if (std::ifstream(in_path, std::ios::binary).good() == false || fs::is_directory(in_path, ec))
        why = "cannot read the input file '" + in_path + "'";
    else if (pipeline && !pipeline->empty() && !adacpp::ngeom::parse_track(*pipeline))
        why = "unknown tessellation track '" + *pipeline + "' (see tess_tracks())";
    else if (!fs::path(out_path).parent_path().empty() && !fs::is_directory(fs::path(out_path).parent_path(), ec))
        why = "cannot write the output '" + out_path + "': its directory does not exist";
    else if (subset)
        why = "no product matched include_guids, or the output '" + out_path + "' could not be written";
    else
        why = "the input '" + in_path + "' holds no readable model, or the output '" + out_path +
              "' could not be written";
    throw std::runtime_error(std::string(verb) + " failed: " + why);
}

// Native STEP -> GLB file: stream the .stp, tessellate each solid, bake its world transform(s) and
// colour, and write a merge-by-colour GLB matching the adapy viewer's structure. The threaded core
// now lives in step_to_glb_stream.h (adacpp::stream_step_to_glb) so the standalone OCC-free STP2GLB
// CLI can reuse it without nanobind/OCCT. This thin wrapper keeps the existing python binding.
int stream_step_to_glb_impl(const std::string &in_path, const std::string &out_path, double deflection,
                            double angular_deg, int num_threads, bool meshopt, double model_scale, bool face_regions,
                            const std::string &pipeline, bool pin_boundary) {
    const int n = (int) adacpp::stream_step_to_glb(in_path, out_path, deflection, angular_deg, num_threads, meshopt,
                                                   /*spill_dir=*/"", model_scale, face_regions, pipeline, pin_boundary);
    if (n < 0)
        throw_convert_failure("stream_step_to_glb", in_path, out_path, &pipeline);
    return n;
}

// Native OCC-free IFC -> GLB (IfcResolver: geometry + colour + spatial tree, baked to metres).
// Parallel: LPT-ordered products across `num_threads` workers (0 = cgroup-aware auto). Returns the
// number of products written; throws on error (the binding turns it into a RuntimeError).
int stream_ifc_to_glb_impl(const std::string &in_path, const std::string &out_path, double deflection,
                           double angular_deg, bool meshopt, double model_scale, int num_threads,
                           const std::string &pipeline, bool face_regions, bool pin_boundary,
                           const std::vector<std::string> &include_guids) {
    const int n = (int) adacpp::stream_ifc_to_glb(in_path, out_path, deflection, angular_deg, meshopt,
                                                  /*spill_dir=*/"", model_scale, num_threads, pipeline, face_regions,
                                                  pin_boundary, include_guids);
    if (n < 0)
        throw_convert_failure("stream_ifc_to_glb", in_path, out_path, &pipeline, !include_guids.empty());
    return n;
}

// The mesh file format `fmt` names; none for anything but "obj" and "stl" (either in capitals too).
static std::optional<adacpp::MeshFormat> parse_mesh_format(const std::string &fmt) {
    if (fmt == "obj" || fmt == "OBJ")
        return adacpp::MeshFormat::OBJ;
    if (fmt == "stl" || fmt == "STL")
        return adacpp::MeshFormat::STL;
    return std::nullopt;
}

// Threaded OCC-free STEP -> STL / OBJ (same reader + parallel tessellation as the GLB core, but bakes
// world placements and streams triangles to a binary STL or Wavefront OBJ). Returns the triangle
// count, or -1 on error. `fmt` is "stl" or "obj".
long stream_step_to_mesh_impl(const std::string &in_path, const std::string &out_path, const std::string &fmt,
                              double deflection, double angular_deg, int num_threads, double model_scale) {
    const std::optional<adacpp::MeshFormat> mf = parse_mesh_format(fmt);
    if (!mf)
        throw std::invalid_argument("stream_step_to_mesh: fmt must be 'obj' or 'stl', got '" + fmt + "'");
    const long n = adacpp::stream_step_to_mesh(in_path, out_path, *mf, deflection, angular_deg, num_threads,
                                               /*spill_dir=*/"", model_scale);
    if (n < 0)
        throw_convert_failure("stream_step_to_mesh", in_path, out_path);
    return n;
}

// GLB model diff: parse two GLBs into per-element summaries, match them, and emit colour ops keyed by
// node_id (== frontend rangeId) + a removed-overlay GLB (ref-only geometry). One model parsed at a
// time (never both full models resident). Returns {ops:[(node_id,status)], removed:[…], added:[…],
// counts:{…}, overlay:bytes}. status: 0=unchanged 1=added 2=removed 3=modified.
// Path-based + mmap'd so the multi-GB GLBs never enter RSS (file stays page-cache-backed) and never
// round-trip through Python bytes. Memory model: summarise scene then ref, ONE mesh node decoded at a
// time (peak = largest material chunk), only the KB-scale summary tables survive to match. The
// removed overlay re-scans the ref and keeps ONLY the removed elements' triangles.
// Native-only: summarize_glb_file is mmap/POSIX-backed (#ifndef __EMSCRIPTEN__ in glb_diff_native.h).
// The browser gets GLB-diff from the standalone adacpp_glb_diff embind module (glb_diff_wasm.cpp).
#ifndef __EMSCRIPTEN__
nb::dict glb_diff_impl(const std::string &scene_path, const std::string &ref_path, const std::string &mode_s,
                       double tol, uint32_t overlay_rgba) {
    using namespace adacpp::gdiff;
    // Throws std::invalid_argument (a Python ValueError) for an unknown mode, before any file is read.
    const Mode mode = parse_mode(mode_s);

    std::vector<ElementSummary> ss = summarize_glb_file(scene_path);
    std::vector<ElementSummary> rs = summarize_glb_file(ref_path);

    DiffResult res = diff_summaries(ss, rs, mode, tol);

    // overlay: re-scan ref, gather ONLY the removed elements' triangles (bounded by the removed set).
    std::string overlay;
    if (!res.removed_node_ids.empty()) {
        std::unordered_set<std::string> keep(res.removed_node_ids.begin(), res.removed_node_ids.end());
        std::vector<float> tris;
        summarize_glb_file(ref_path, &keep, &tris);
        overlay = write_overlay_glb(tris, overlay_rgba);
    }

    nb::dict d;
    nb::list ops;
    for (const DiffOp &o : res.ops)
        ops.append(nb::make_tuple(o.node_id, (int) o.status));
    d["ops"] = ops;
    nb::list rem, add;
    for (const std::string &id : res.removed_node_ids)
        rem.append(id);
    for (const std::string &id : res.added_node_ids)
        add.append(id);
    d["removed"] = rem;
    d["added"] = add;
    nb::dict counts;
    counts["added"] = res.n_added;
    counts["removed"] = res.n_removed;
    counts["modified"] = res.n_modified;
    counts["unchanged"] = res.n_unchanged;
    d["counts"] = counts;
    d["overlay"] = nb::bytes(overlay.data(), overlay.size());
    return d;
}
#endif // __EMSCRIPTEN__

// Single-threaded, mmap-free STEP -> GLB (the wasm/OPFS core, exercised natively here as a parity
// oracle). Creates a temp spill dir, runs step_to_glb_single, returns the triangle count.
long scan_ifc_members_to_jsonl_impl(const std::string &in_path, const std::string &out_path) {
    // write_members_jsonl scans whatever it can open: an unreadable input would look like an empty model.
    std::error_code ec;
    if (!std::ifstream(in_path, std::ios::binary).good() || std::filesystem::is_directory(in_path, ec))
        throw_convert_failure("scan_ifc_members_to_jsonl", in_path, out_path);
    const long n = adacpp::ifc_read::write_members_jsonl(in_path, out_path);
    if (n < 0)
        throw_convert_failure("scan_ifc_members_to_jsonl", in_path, out_path);
    return n;
}

long stream_step_to_glb_st_impl(const std::string &in_path, const std::string &out_path, double deflection,
                                double angular_deg, bool meshopt) {
    std::string tmpl = adacpp::temp_template("adacpp_glbst");
    char *dir = ::mkdtemp(tmpl.data());
    if (!dir)
        throw std::runtime_error("stream_step_to_glb_st failed: cannot create a temporary spill directory");
    long n = adacpp::step_to_glb_single(in_path, out_path, dir, deflection, angular_deg, meshopt);
    ::rmdir(dir);
    if (n < 0)
        throw_convert_failure("stream_step_to_glb_st", in_path, out_path);
    return n;
}

// ----------------------------------------------------------------------------
// pyocc bridge — wrap an existing OCCT TopoDS_Shape (typically created in
// pythonocc-core or another nanobind-bound module) into an adacpp.cad
// ShapeHandle. Pointer must point at a valid C++ TopoDS_Shape; we copy the
// shape (cheap, refcounted value type), so source lifetime is irrelevant
// after this call. Available on both targets — only callers with access to
// a TopoDS_Shape pointer can use it (pythonocc-core on native; potentially
// other adacpp-wasm modules in the future).
// ----------------------------------------------------------------------------

ShapeHandle from_topods_pointer_impl(uintptr_t ptr) {
    if (ptr == 0) {
        throw std::runtime_error("from_topods_pointer: null pointer");
    }
    const TopoDS_Shape *shape = reinterpret_cast<const TopoDS_Shape *>(ptr);
    return ShapeHandle(*shape);
}

// ----------------------------------------------------------------------------
// bbox: axis-aligned bounding box query
// ----------------------------------------------------------------------------

// Returns {xmin, ymin, zmin, xmax, ymax, zmax} — same order as OCCT's
// Bnd_Box::Get and as adapy.occ.utils.get_boundingbox, so this slots in as
// a drop-in replacement for callers using either side.
std::array<double, 6> bbox_impl(const ShapeHandle &sh, bool optimal = true) {
    const TopoDS_Shape &shape = require_shape(sh.topods(), "bbox");
    Bnd_Box bb;
    if (optimal) {
        // AddOptimal uses geometric extents (BSpline/B-rep aware) for a tight
        // bbox; default Add inflates by shape tolerance (~1e-7) which would
        // surprise callers querying a primitive's natural bbox.
        //
        // useTriangulation=False forces the analytic path — without this, OCCT
        // returns the *mesh* bbox if a triangulation is already cached on the
        // shape, which jitters ±1e-7 for box and ±0.1 for sphere/cylinder
        // depending on tessellation deflection. Callers asking for `bbox(shape)`
        // expect geometric extents, not mesh extents.
        BRepBndLib::AddOptimal(shape, bb,
                               /*useTriangulation=*/Standard_False,
                               /*useShapeTolerance=*/Standard_False);
    } else {
        // Fast path: a loose box without AddOptimal's per-surface refinement.
        // AddOptimal samples every BSpline/B-rep face to tighten the box, which
        // costs milliseconds per curved face — orders of magnitude more than a
        // plain corner-extent Add. Callers that only need a rough extent (e.g. an
        // empty-vs-non-empty probe before tessellation) pass optimal=false and
        // avoid that per-face cost. useTriangulation=False keeps it analytic.
        BRepBndLib::Add(shape, bb, /*useTriangulation=*/Standard_False);
    }
    if (bb.IsVoid()) {
        throw std::runtime_error("bbox: empty bounding box (shape has no geometry)");
    }
    Standard_Real xmin, ymin, zmin, xmax, ymax, zmax;
    bb.Get(xmin, ymin, zmin, xmax, ymax, zmax);
    return {xmin, ymin, zmin, xmax, ymax, zmax};
}

// obb: oriented bounding box query
// ----------------------------------------------------------------------------

// Mirrors OCC.Extend.ShapeFactory.get_oriented_boundingbox (optimal OBB via
// triangulation). Returns the world-space barycenter and the three OBB
// half-sizes; the orientation axes are not exposed (callers reconstruct an
// axis-aligned span from centre +/- half-size, matching the adapy walls path).
std::pair<std::array<double, 3>, std::array<double, 3>> obb_impl(const ShapeHandle &sh) {
    const TopoDS_Shape &shape = require_shape(sh.topods(), "obb");
    Bnd_OBB obb;
    BRepBndLib::AddOBB(shape, obb,
                       /*useTriangulation=*/Standard_True,
                       /*isOptimal=*/Standard_True,
                       /*useShapeTolerance=*/Standard_False);
    if (obb.IsVoid()) {
        throw std::runtime_error("obb: empty bounding box (shape has no geometry)");
    }
    const gp_Pnt c = obb.Center();
    return {{c.X(), c.Y(), c.Z()}, {obb.XHSize(), obb.YHSize(), obb.ZHSize()}};
}

// ----------------------------------------------------------------------------
// STEP read / glTF write — temp-file roundtrip
// ----------------------------------------------------------------------------
//
// OCCT's STEP/glTF readers/writers operate on filenames, not memory streams.
// To present a `bytes -> ShapeHandle` / `ShapeHandle -> bytes` API, we write
// to a temp file in the system temp dir and let OCCT read/write through that.
// Under pyodide that dir is MEMFS (in-memory), so this is purely a memcpy
// detour with no real disk I/O — same speed as a memory-stream API would give.

// Allocate a unique, not-yet-existing path in the system temp directory.
// Cross-platform replacement for POSIX mkstemp (no <unistd.h> on Windows).
std::filesystem::path make_temp_path(const char *prefix, const char *suffix) {
    static std::atomic<unsigned long long> counter{0};
    std::random_device rd;
    const std::filesystem::path dir = std::filesystem::temp_directory_path();
    for (int attempt = 0; attempt < 100; ++attempt) {
        std::ostringstream name;
        name << prefix << '_' << rd() << '_' << counter.fetch_add(1) << suffix;
        std::filesystem::path candidate = dir / name.str();
        std::error_code ec;
        if (!std::filesystem::exists(candidate, ec)) {
            return candidate;
        }
    }
    throw std::runtime_error("make_temp_path: could not allocate a unique temp file");
}

// Before OCCT reads a file: with the places of its parts beyond any limit it would not end, or crash.
void refuse_too_many_places(const nb::bytes &data, const char *verb) {
    const std::string why = adacpp::step::too_many_places(std::string_view(data.c_str(), data.size()));
    if (!why.empty())
        throw std::runtime_error(std::string(verb) + ": " + why);
}

ShapeHandle read_step_bytes_impl(nb::bytes data) {
    refuse_too_many_places(data, "read_step_bytes");
    const std::filesystem::path tmp = make_temp_path("adacpp_step", ".stp");
    const std::string tmpname = tmp.string();
    {
        std::ofstream out(tmpname, std::ios::binary);
        if (!out) {
            throw std::runtime_error("read_step_bytes: failed to create temp file");
        }
        out.write(data.c_str(), static_cast<std::streamsize>(data.size()));
        if (!out) {
            std::error_code ec;
            std::filesystem::remove(tmp, ec);
            throw std::runtime_error("read_step_bytes: failed to materialize temp file");
        }
    }

    // Millimetres, whatever the unit of the file and whatever unit the process is left at: other code that uses the
    // same OCCT libraries sets this process-wide parameter too, and need not put it back.
    const InterfaceStaticCValGuard cascade_unit_guard("xstep.cascade.unit", "MM");
    STEPControl_Reader reader;
    const IFSelect_ReturnStatus status = reader.ReadFile(tmpname.c_str());
    std::error_code ec;
    std::filesystem::remove(tmp, ec);
    if (status != IFSelect_RetDone) {
        throw std::runtime_error("read_step_bytes: STEPControl_Reader could not parse the input");
    }
    reader.TransferRoots();
    const TopoDS_Shape shape = reader.OneShape();
    if (shape.IsNull()) {
        throw std::runtime_error("read_step_bytes: no transferable shape (empty STEP?)");
    }
    return ShapeHandle(shape);
}

// A gp_Trsf from the top 3 rows of a 4x4 affine, row-major (12 doubles). gp_Trsf holds
// only rigid motions times ONE scale factor, and gp_Trsf::SetValues does not check: handed a
// stretch it quietly turns it into a uniform scale by the cube root of the determinant (x2 in
// x alone comes back as x1.26 on every axis). So check first -- the 3x3 part M must satisfy
// M^T M = s^2 I -- and throw std::invalid_argument (ValueError in Python) otherwise.
gp_Trsf trsf_from_affine12(const std::array<double, 12> &m, const char *who) {
    const double a[3][3] = {{m[0], m[1], m[2]}, {m[4], m[5], m[6]}, {m[8], m[9], m[10]}};
    double g[3][3];
    for (int i = 0; i < 3; ++i)
        for (int j = 0; j < 3; ++j)
            g[i][j] = a[0][i] * a[0][j] + a[1][i] * a[1][j] + a[2][i] * a[2][j];
    const double s2 = (g[0][0] + g[1][1] + g[2][2]) / 3.0;
    bool ok = s2 > 1e-24;
    for (int i = 0; ok && i < 3; ++i)
        for (int j = 0; ok && j < 3; ++j)
            ok = std::abs(g[i][j] - (i == j ? s2 : 0.0)) <= 1e-9 * s2;
    if (!ok)
        throw std::invalid_argument(std::string(who) + ": matrix must be a rigid or uniform-scale transform");
    gp_Trsf trsf;
    trsf.SetValues(m[0], m[1], m[2], m[3], m[4], m[5], m[6], m[7], m[8], m[9], m[10], m[11]);
    return trsf;
}

// Recursively collect simple shapes from an OCAF label tree, applying assembly
// component locations and reading each label's name + color. Port of adapy's
// read_step_file_with_names_colors traversal (assembly → components → simple
// shapes + their sub-shapes). A coloured solid inside a part therefore comes twice: in
// the part and as a sub-shape of it. With `each_solid_once` a part whose solids have
// colours of their own is listed as those solids instead, see list_part_once.
void collect_step_shapes(const Handle(XCAFDoc_ShapeTool) & st, const Handle(XCAFDoc_ColorTool) & ct,
                         const TDF_Label &lab, const TopLoc_Location &loc, bool each_solid_once,
                         std::vector<StepShapeData> &out) {
    // Name and colour of a label; the shape is `raw`, which add() places.
    auto describe = [&](const TDF_Label &shape_lab, const TopoDS_Shape &raw) {
        std::string name;
        Handle(TDataStd_Name) nm;
        if (shape_lab.FindAttribute(TDataStd_Name::GetID(), nm)) {
            name = TCollection_AsciiString(nm->Get()).ToCString();
        }
        std::array<double, 3> color{0.5, 0.5, 0.5};
        bool has_color = false;
        Quantity_Color c;
        if (ct->GetColor(shape_lab, XCAFDoc_ColorGen, c) || ct->GetColor(shape_lab, XCAFDoc_ColorSurf, c) ||
            ct->GetColor(shape_lab, XCAFDoc_ColorCurv, c) || ct->GetColor(raw, XCAFDoc_ColorGen, c) ||
            ct->GetColor(raw, XCAFDoc_ColorSurf, c) || ct->GetColor(raw, XCAFDoc_ColorCurv, c)) {
            color = {c.Red(), c.Green(), c.Blue()};
            has_color = true;
        }
        return StepShapeData{ShapeHandle(raw), name, color, has_color};
    };
    auto add = [&](StepShapeData d) {
        if (!loc.IsIdentity())
            d.shape = ShapeHandle(BRepBuilderAPI_Transform(d.shape.topods(), loc.Transformation()).Shape());
        out.push_back(std::move(d));
    };
    auto list_part_once = [&](const StepShapeData &part, const TDF_LabelSequence &subs) {
        TopTools_IndexedMapOfShape solids; // the solids with a label, and what it says
        std::vector<StepShapeData> labelled;
        bool own_color = false;
        for (int i = 1; i <= subs.Length(); ++i) {
            const TopoDS_Shape raw = st->GetShape(subs.Value(i));
            if (raw.IsNull() || raw.ShapeType() != TopAbs_SOLID || solids.Contains(raw))
                continue;
            solids.Add(raw);
            labelled.push_back(describe(subs.Value(i), raw));
            own_color = own_color || labelled.back().has_color;
        }
        if (!own_color) {
            add(part);
            return;
        }
        // Loose shells, faces and wires beside the solids (a surface model in the same
        // representation) go into one more entry after them.
        TopoDS_Compound rest;
        BRep_Builder().MakeCompound(rest);
        bool has_rest = false;
        const std::function<void(const TopoDS_Shape &)> walk = [&](const TopoDS_Shape &shape) {
            if (shape.ShapeType() < TopAbs_SOLID) {
                for (TopoDS_Iterator it(shape); it.More(); it.Next())
                    walk(it.Value());
            } else if (shape.ShapeType() == TopAbs_SOLID) {
                const int at = solids.FindIndex(shape);
                StepShapeData d = at ? labelled[at - 1] : part;
                if (d.name.empty())
                    d.name = part.name;
                if (!d.has_color) {
                    d.color = part.color;
                    d.has_color = part.has_color;
                }
                d.shape = ShapeHandle(shape);
                add(std::move(d));
            } else {
                BRep_Builder().Add(rest, shape);
                has_rest = true;
            }
        };
        walk(part.shape.topods());
        if (has_rest)
            add(StepShapeData{ShapeHandle(rest), part.name, part.color, part.has_color});
    };

    if (st->IsAssembly(lab)) {
        TDF_LabelSequence comps;
        st->GetComponents(lab, comps);
        for (int i = 1; i <= comps.Length(); ++i) {
            TDF_Label comp = comps.Value(i);
            if (st->IsReference(comp)) {
                TDF_Label ref;
                st->GetReferredShape(comp, ref);
                collect_step_shapes(st, ct, ref, loc * st->GetLocation(comp), each_solid_once, out);
            }
        }
    } else if (st->IsSimpleShape(lab)) {
        const StepShapeData part = describe(lab, st->GetShape(lab));
        TDF_LabelSequence subs;
        st->GetSubShapes(lab, subs);
        if (each_solid_once) {
            list_part_once(part, subs);
            return;
        }
        add(part);
        for (int i = 1; i <= subs.Length(); ++i) {
            const TDF_Label sub = subs.Value(i);
            add(describe(sub, st->GetShape(sub)));
        }
    }
}

// The shapes of read_step_shapes from our own reader, without `matrix`; or why not, for the file as a whole: OCCT's
// reader can't read the rest of a file alone.
std::string native_step_shapes(std::string_view data, const std::string &unit, bool each_solid_once,
                               std::vector<StepShapeData> &out) {
    static const std::map<std::string, double> units = {{"M", 1.0}, {"CM", 0.01}, {"MM", 0.001}};
    const auto asked = units.find(unit);
    if (asked == units.end())
        return "the unit " + unit;
    if (std::string why = adacpp::step::WholeFile(data).why_not(); !why.empty())
        return why;
    const adacpp::step::StreamIndex idx(data);
    adacpp::step::Resolver r(idx);
    const adacpp::step::ShapeList list = adacpp::step::shape_list(idx, r);
    if (!list.not_taken.empty())
        return list.not_taken;
    const double to_unit = list.metres / asked->second;
    const auto entry = [](const TopoDS_Shape &shape, const std::string &name,
                          const std::optional<adacpp::step::ShapeList::Rgb> &colour) {
        StepShapeData d{ShapeHandle(shape), name};
        d.made_by = "native";
        d.has_color = colour.has_value();
        d.color = colour.value_or(d.color);
        return d;
    };
    std::vector<std::vector<StepShapeData>> entries; // of each part, where it was made
    for (const auto &part : list.parts) {
        std::map<long, TopoDS_Shape> made; // solids, and faces if one has a colour
        std::set<int> edges;
        TopoDS_Compound all;
        BRep_Builder().MakeCompound(all);
        for (const long body : part.bodies) {
            const std::string number = "#" + std::to_string(body) + ": ";
            const adacpp::step::ShapeSolid s =
                adacpp::step::shape_solid(r, body, part.scale * list.metres * 1000, part.scale * to_unit);
            if (!s.why.empty())
                return s.why;
            r.clear_geom_cache();
            if (part.bodies.size() > 1)
                for (const int e : s.edges)
                    if (!edges.insert(e).second)
                        return number + "an edge of two solids or shells";
            const auto solid = adacpp::kernel::occt::make_handle(s.solid);
            if (!solid)
                return number + solid.error().detail;
            if (solid->edges != s.edges.size())
                return number + "edges in one place";
            made[body] = solid->shape.topods();
            BRep_Builder().Add(all, made[body]);
            if (!part.subs.empty()) {
                size_t i = 0;
                for (TopExp_Explorer f(made[body], TopAbs_FACE); f.More(); f.Next(), ++i)
                    if (i < s.faces.size())
                        made[s.faces[i]] = f.Current();
                if (i != s.faces.size())
                    return number + "a face in several parts";
            }
        }
        std::vector<StepShapeData> &of_part = entries.emplace_back();
        const auto solid = [&](long id) {
            return std::find(part.bodies.begin(), part.bodies.end(), id) != part.bodies.end();
        };
        std::map<long, adacpp::step::ShapeList::Rgb> solid_colours;
        for (const auto &sub : part.subs) {
            if (!made.count(sub.id))
                return "#" + std::to_string(sub.id) + ": a colour of a shell";
            if (sub.colour && solid(sub.id))
                solid_colours[sub.id] = *sub.colour;
        }
        if (each_solid_once && !solid_colours.empty()) {
            for (const long body : part.bodies) {
                const auto own = solid_colours.find(body);
                of_part.push_back(entry(made[body], part.name, own == solid_colours.end() ? part.colour : own->second));
            }
            continue;
        }
        of_part.push_back(
            entry(part.bodies.size() == 1 ? made[part.bodies[0]] : TopoDS_Shape(all), part.name, part.colour));
        for (const auto &sub : part.subs)
            if (!each_solid_once)
                of_part.push_back(entry(made[sub.id], "", sub.colour));
    }
    for (const auto &use : list.uses) {
        const adacpp::step::Mat4 &m = use.placement;
        gp_Trsf at;
        const bool moved = !adacpp::step::mat4::is_identity(m);
        if (moved)
            at.SetValues(m[0], m[4], m[8], m[12] * to_unit, m[1], m[5], m[9], m[13] * to_unit, m[2], m[6], m[10],
                         m[14] * to_unit);
        for (StepShapeData d : entries[use.part]) {
            if (moved)
                d.shape = ShapeHandle(BRepBuilderAPI_Transform(d.shape.topods(), at).Shape());
            out.push_back(std::move(d));
        }
    }
    return {};
}

// Test hook: (why not, shapes) of the native reader alone, in the file's order.
nb::tuple step_shapes_native_impl(nb::bytes data) {
    std::vector<StepShapeData> out;
    const std::string why = native_step_shapes(std::string_view(data.c_str(), data.size()), "M", false, out);
    return nb::make_tuple(why, out);
}

// Why OCCT's reader can't be given the file; empty if it can. It would follow a solid that refers to itself without an
// end, or crash, and go through the same faces again and again. Nested curves and shells are no trouble to it.
std::string bad_solid_in(std::string_view data) {
    const adacpp::step::StreamIndex idx(data);
    adacpp::step::Resolver r(idx);
    for (const long id : idx.lists.roots) {
        r.resolve_root(id);
        if (!r.circular_solid().empty())
            return "a solid refers to itself: " + r.circular_solid();
        if (r.over_limit_solid().find("too-many-pieces:faces") != std::string::npos)
            return "a solid is over a limit: " + r.over_limit_solid();
        r.clear_geom_cache();
    }
    return {};
}

// Read a STEP file (from bytes) via OCAF, returning each shape with its name +
// color. Port of StepStore + read_step_file_with_names_colors for the adacpp
// doc backend (STEP import with no pythonocc).
//
// `matrix`, when given, is applied to every shape after its assembly locations and the
// unit conversion (so its translation is in `unit`) -- the import-time scale / translate /
// rotate adapy's Part.read_step_file offers.
// Same convention as transform_impl: the top 3 rows of a 4x4 affine, row-major.
// Rigid and uniform-scale only; gp_Trsf cannot hold anything else.
std::vector<StepShapeData> read_step_shapes_impl(nb::bytes data, const std::string &unit,
                                                 const std::optional<std::array<double, 12>> &matrix,
                                                 bool each_solid_once) {
    // Validate before reading the file: a bad matrix is caller error, not a bad STEP.
    const gp_Trsf user_trsf = matrix ? trsf_from_affine12(*matrix, "read_step_shapes") : gp_Trsf();

    const auto moved_by_user = [&](std::vector<StepShapeData> &shapes) {
        // copy=true: a scaled gp_Trsf cannot live in a TopLoc_Location, so the geometry
        // itself is rewritten -- the same thing transform_impl does for one shape.
        if (matrix)
            for (auto &d : shapes)
                d.shape = ShapeHandle(BRepBuilderAPI_Transform(d.shape.topods(), user_trsf, true).Shape());
    };
    std::vector<StepShapeData> out;
    std::string reason = "not asked for: ADACPP_STEP_SHAPES isn't native";
    if (const char *way = std::getenv("ADACPP_STEP_SHAPES"); way && std::string_view(way) == "native") {
        // The C++ runtime allocates what a thread needs for exceptions at its first one, and ends the process if it
        // can't. Without this that is so when the first one says that memory has run out.
        [[maybe_unused]] const volatile int ready = std::uncaught_exceptions(); // volatile, or it isn't called
        try {
            reason = native_step_shapes(std::string_view(data.c_str(), data.size()), unit, each_solid_once, out);
            if (reason.empty()) {
                moved_by_user(out);
                return out;
            }
        } catch (const Standard_OutOfMemory &) {
            throw std::bad_alloc();
        } catch (const std::bad_alloc &) { // OCCT's reader needs more
            throw;
        } catch (const std::exception &no) { // of the parser
            reason = no.what();
            out.clear();
        }
        std::string bad;
        try {
            bad = bad_solid_in(std::string_view(data.c_str(), data.size()));
        } catch (const std::bad_alloc &) {
            throw;
        } catch (const std::exception &) { // of the parser: left to OCCT's reader
        }
        if (!bad.empty())
            throw std::runtime_error("read_step_shapes: " + bad);
    }

    refuse_too_many_places(data, "read_step_shapes");

    // Convert the STEP file's native length unit to `unit` on read — mirrors
    // StepStore's "xstep.cascade.unit" so e.g. a 10 m plate reads as 10.0 not
    // 10000. A process-global Interface_Static parameter: the guard puts the
    // caller's value back on exit, or it leaks into later reads.
    const InterfaceStaticCValGuard cascade_unit_guard("xstep.cascade.unit", unit.c_str());
    const std::filesystem::path tmp = make_temp_path("adacpp_step_read", ".stp");
    {
        std::ofstream f(tmp.string(), std::ios::binary);
        f.write(data.c_str(), static_cast<std::streamsize>(data.size()));
    }
    STEPCAFControl_Reader reader;
    reader.SetColorMode(Standard_True);
    reader.SetNameMode(Standard_True);
    if (reader.ReadFile(tmp.string().c_str()) != IFSelect_RetDone) {
        std::filesystem::remove(tmp);
        throw std::runtime_error("read_step_shapes: STEPCAFControl_Reader could not parse the input");
    }
    Handle(TDocStd_Document) doc = new TDocStd_Document(TCollection_ExtendedString("MDTV-XCAF"));
    const bool ok = reader.Transfer(doc);
    std::filesystem::remove(tmp);
    if (!ok)
        throw std::runtime_error("read_step_shapes: transfer to OCAF document failed");

    Handle(XCAFDoc_ShapeTool) st = XCAFDoc_DocumentTool::ShapeTool(doc->Main());
    Handle(XCAFDoc_ColorTool) ct = XCAFDoc_DocumentTool::ColorTool(doc->Main());
    TDF_LabelSequence free_shapes;
    st->GetFreeShapes(free_shapes);
    for (int i = 1; i <= free_shapes.Length(); ++i) {
        collect_step_shapes(st, ct, free_shapes.Value(i), TopLoc_Location(), each_solid_once, out);
    }
    for (StepShapeData &d : out)
        d.reason = reason;
    moved_by_user(out);
    return out;
}

// STEP bytes -> GLB bytes in one pass, keeping the OCAF document intact end to end.
//
// The colour-preserving counterpart to read_step_bytes + write_glb_bytes, which lose it twice over:
// read_step_bytes uses the plain STEPControl_Reader (no XCAF layer, so STYLED_ITEM is never even
// looked at) and fuses everything via OneShape(); write_glb_bytes then builds an empty document with
// no ColorTool. The result is a GLB with zero materials, which a viewer renders in its own default
// grey. Handing RWGltf the document STEPCAFControl_Reader produced keeps the names, the assembly
// tree, and both solid-level and per-face colours, without flattening to a shape list (a flat list
// re-emits a solid AND each of its faces, duplicating the geometry).
nb::bytes step_bytes_to_glb_bytes_impl(nb::bytes data, double linear_deflection, double angular_deg,
                                       const std::string &unit) {
    if (linear_deflection <= 0.0)
        linear_deflection = 0.1;
    refuse_too_many_places(data, "step_bytes_to_glb_bytes");
    // The unit to read in. A process-global Interface_Static parameter: the guard puts the caller's
    // value back on exit, or it leaks into later reads.
    const InterfaceStaticCValGuard cascade_unit_guard("xstep.cascade.unit", unit.c_str());

    const std::filesystem::path tmp_in = make_temp_path("adacpp_step_glb_in", ".stp");
    {
        std::ofstream f(tmp_in.string(), std::ios::binary);
        f.write(data.c_str(), static_cast<std::streamsize>(data.size()));
    }

    Handle(TDocStd_Document) doc = new TDocStd_Document(TCollection_ExtendedString("MDTV-XCAF"));
    {
        STEPCAFControl_Reader reader;
        reader.SetColorMode(Standard_True);
        reader.SetNameMode(Standard_True);
        reader.SetLayerMode(Standard_True);
        const IFSelect_ReturnStatus st = reader.ReadFile(tmp_in.string().c_str());
        if (st != IFSelect_RetDone) {
            std::error_code ec;
            std::filesystem::remove(tmp_in, ec);
            throw std::runtime_error("step_bytes_to_glb_bytes: STEPCAFControl_Reader could not parse the input");
        }
        if (!reader.Transfer(doc)) {
            std::error_code ec;
            std::filesystem::remove(tmp_in, ec);
            throw std::runtime_error("step_bytes_to_glb_bytes: transfer to OCAF document failed");
        }
    }
    std::error_code ec_in;
    std::filesystem::remove(tmp_in, ec_in);

    // RWGltf needs a triangulation per face; mesh every shape the document holds.
    Handle(XCAFDoc_ShapeTool) shapeTool = XCAFDoc_DocumentTool::ShapeTool(doc->Main());
    TDF_LabelSequence labels;
    shapeTool->GetFreeShapes(labels);
    for (int i = 1; i <= labels.Length(); ++i) {
        const TopoDS_Shape shape = shapeTool->GetShape(labels.Value(i));
        if (shape.IsNull())
            continue;
        // MSVC only defines M_PI under _USE_MATH_DEFINES; spell the conversion out.
        constexpr double deg2rad = 3.14159265358979323846 / 180.0;
        BRepMesh_IncrementalMesh(shape, linear_deflection,
                                 /*relative=*/Standard_False, angular_deg * deg2rad,
                                 /*parallel=*/Standard_True);
    }

    const std::filesystem::path tmp = make_temp_path("adacpp_glb", ".glb");
    const std::string tmpname = tmp.string();
    {
        RWGltf_CafWriter writer(TCollection_AsciiString(tmpname.c_str()), /*isBinary=*/Standard_True);
        // Same Z-up + compact-transform configuration as write_glb_bytes, so both writers
        // land in the adapy viewer's orientation.
        writer.ChangeCoordinateSystemConverter().SetInputCoordinateSystem(RWMesh_CoordinateSystem_Zup);
        writer.SetTransformationFormat(RWGltf_WriterTrsfFormat_Compact);
        TColStd_IndexedDataMapOfStringString fileInfo;
        fileInfo.Add(TCollection_AsciiString("Authors"), TCollection_AsciiString("adacpp"));
        const Message_ProgressRange progress;
        if (!writer.Perform(doc, fileInfo, progress)) {
            std::error_code ec;
            std::filesystem::remove(tmp, ec);
            throw std::runtime_error("step_bytes_to_glb_bytes: RWGltf_CafWriter::Perform failed");
        }
    }

    std::ifstream f(tmpname, std::ios::binary | std::ios::ate);
    if (!f.is_open()) {
        std::error_code ec;
        std::filesystem::remove(tmp, ec);
        throw std::runtime_error("step_bytes_to_glb_bytes: failed to re-open temp file");
    }
    const auto size = static_cast<std::size_t>(f.tellg());
    f.seekg(0, std::ios::beg);
    std::vector<char> buffer(size);
    if (size > 0)
        f.read(buffer.data(), size);
    f.close();
    std::error_code ec;
    std::filesystem::remove(tmp, ec);
    return nb::bytes(buffer.data(), buffer.size());
}

nb::bytes write_glb_bytes_impl(const ShapeHandle &sh, double linear_deflection) {
    const TopoDS_Shape &shape = require_shape(sh.topods(), "write_glb_bytes");
    if (linear_deflection <= 0.0)
        linear_deflection = 0.1;

    // RWGltf needs a triangulation per face; mesh in-place on the shape.
    // Angular 0.2 rad (~11.5deg) rather than OCC's loose 0.5 default so large-radius
    // arcs (curved beams, big pipes) stay smooth — see append_shape_triangles.
    BRepMesh_IncrementalMesh(shape, linear_deflection,
                             /*relative=*/Standard_False,
                             /*angular=*/0.2,
                             /*parallel=*/Standard_True);

    // Wrap the shape in a CAF document — RWGltf_CafWriter consumes one.
    Handle(TDocStd_Document) doc = new TDocStd_Document(TCollection_ExtendedString("MDTV-XCAF"));
    Handle(XCAFDoc_ShapeTool) shapeTool = XCAFDoc_DocumentTool::ShapeTool(doc->Main());
    shapeTool->AddShape(shape);

    const std::filesystem::path tmp = make_temp_path("adacpp_glb", ".glb");
    const std::string tmpname = tmp.string(); // RWGltf_CafWriter opens by name.

    {
        RWGltf_CafWriter writer(TCollection_AsciiString(tmpname.c_str()),
                                /*isBinary=*/Standard_True);
        // Match adapy's gltf_writer.to_gltf() configuration so the produced
        // GLB renders identically in the adapy viewer:
        //   - Z-up source coordinate system (CAD convention) — RWGltf
        //     internally rotates to glTF's Y-up runtime convention so the
        //     viewer doesn't see sideways/upside-down models.
        //   - Compact node transforms: smaller JSON, what the viewer expects.
        writer.ChangeCoordinateSystemConverter().SetInputCoordinateSystem(RWMesh_CoordinateSystem_Zup);
        writer.SetTransformationFormat(RWGltf_WriterTrsfFormat_Compact);

        TColStd_IndexedDataMapOfStringString fileInfo;
        fileInfo.Add(TCollection_AsciiString("Authors"), TCollection_AsciiString("adacpp"));
        const Message_ProgressRange progress;
        if (!writer.Perform(doc, fileInfo, progress)) {
            std::error_code ec;
            std::filesystem::remove(tmp, ec);
            throw std::runtime_error("write_glb_bytes: RWGltf_CafWriter::Perform failed");
        }
    }

    std::ifstream f(tmpname, std::ios::binary | std::ios::ate);
    if (!f.is_open()) {
        std::error_code ec;
        std::filesystem::remove(tmp, ec);
        throw std::runtime_error("write_glb_bytes: failed to re-open temp file");
    }
    const auto size = static_cast<std::size_t>(f.tellg());
    f.seekg(0, std::ios::beg);
    std::vector<char> buffer(size);
    if (size > 0)
        f.read(buffer.data(), size);
    f.close();
    std::error_code ec;
    std::filesystem::remove(tmp, ec);

    return nb::bytes(buffer.data(), buffer.size());
}

// ----------------------------------------------------------------------------
// Shape-algebra verbs — mirror adapy's OccBackend (ada/cad/__init__.py) so an
// adacpp/pythonocc backend swap is behaviour-identical. op strings match
// ada.geom.booleans.BoolOpEnum values ("UNION"/"INTERSECTION"/"DIFFERENCE").
// ----------------------------------------------------------------------------

// The warning for a result that a check refuses. Made once, with the module.
PyObject *doubtful_result_warning = nullptr;

// Tells the caller how a result went: in `list` if there is one, and by a warning if it is refused.
void tell(const adacpp::kernel::Report &report, const std::string &what, std::optional<nb::list> &list) {
    using Checked = adacpp::kernel::Report::Checked;
    if (list) {
        nb::dict d;
        d["checked"] = report.checked == Checked::Full     ? "full"
                       : report.checked == Checked::Usual  ? "usual"
                       : report.checked == Checked::Bounds ? "bounds"
                                                           : "none";
        d["unchecked"] = report.unchecked;
        d["doubt"] = report.doubt;
        list->append(d);
    }
    if (!report.doubt.empty() &&
        PyErr_WarnEx(doubtful_result_warning, (what + " may be wrong: " + report.doubt).c_str(), 1) < 0)
        throw nb::python_error();
}

ShapeHandle boolean_impl(const std::string &op, const ShapeHandle &a, const ShapeHandle &b, bool compare_volumes,
                         std::optional<nb::list> report) {
    using adacpp::kernel::Op;
    static const std::map<std::string, Op> ops = {
        {"DIFFERENCE", Op::Difference}, {"UNION", Op::Union}, {"INTERSECTION", Op::Intersection}};
    const auto asked = ops.find(op);
    if (asked == ops.end())
        throw std::runtime_error("boolean: unknown op '" + op + "'");
    namespace occt = adacpp::kernel::occt;
    const auto made = adacpp::kernel::combine(*adacpp::kernel::exact_kernel(), asked->second, occt::from_handle(a),
                                              occt::from_handle(b), compare_volumes);
    if (!made)
        throw std::runtime_error(made.error().detail);
    tell(made->report, "boolean: the " + op, report);
    return occt::to_handle(made->shape);
}

// m = the top 3 rows of a 4x4 affine matrix, row-major (12 doubles). The
// implicit bottom row is [0,0,0,1] — same convention as gp_Trsf::SetValues and
// adapy's OccBackend.transform. Rigid + uniform-scale only; anything else raises
// rather than being silently turned into a different transform (see trsf_from_affine12).
ShapeHandle transform_impl(const ShapeHandle &sh, const std::array<double, 12> &m, bool copy) {
    return ShapeHandle(BRepBuilderAPI_Transform(sh.topods(), trsf_from_affine12(m, "transform"), copy).Shape());
}

double distance_impl(const ShapeHandle &a, const ShapeHandle &b) {
    BRepExtrema_DistShapeShape dss(a.topods(), b.topods());
    if (!dss.IsDone()) {
        throw std::runtime_error("distance: BRepExtrema_DistShapeShape failed");
    }
    return dss.Value();
}

std::string serialize_impl(const ShapeHandle &sh) {
    TopoDS_Shape shape = sh.topods();
    BRepTools::Clean(shape); // drop cached triangulation → geometry-only string
    std::ostringstream oss;
    BRepTools::Write(shape, oss);
    return oss.str();
}

bool is_valid_impl(const ShapeHandle &sh) {
    return BRepCheck_Analyzer(sh.topods(), Standard_True).IsValid();
}

double volume_impl(const ShapeHandle &sh) {
    GProp_GProps props;
    BRepGProp::VolumeProperties(sh.topods(), props);
    return props.Mass();
}

// Total surface area (GProp). Backend-neutral replacement for tests that
// reach for BRepGProp::SurfaceProperties + GProp_GProps::Mass directly.
double area_impl(const ShapeHandle &sh) {
    GProp_GProps props;
    BRepGProp::SurfaceProperties(sh.topods(), props);
    return props.Mass();
}

// Topological kind of the shape ("solid"/"shell"/"face"/"wire"/"edge"/
// "vertex"/"compound"/"compsolid"). Lets tests classify a built shape without
// isinstance(TopoDS_Solid/Face/Compound) against pythonocc types.
std::string shape_type_impl(const ShapeHandle &sh) {
    switch (require_shape(sh.topods(), "shape_type").ShapeType()) {
    case TopAbs_COMPOUND:
        return "compound";
    case TopAbs_COMPSOLID:
        return "compsolid";
    case TopAbs_SOLID:
        return "solid";
    case TopAbs_SHELL:
        return "shell";
    case TopAbs_FACE:
        return "face";
    case TopAbs_WIRE:
        return "wire";
    case TopAbs_EDGE:
        return "edge";
    case TopAbs_VERTEX:
        return "vertex";
    default:
        return "shape";
    }
}

// Underlying geometric surface kind of a face ("plane"/"cylinder"/"cone"/
// "sphere"/"torus"/"bspline"/"bezier"/...). If `sh` is not a face the first
// face found is used. Replaces BRep_Tool::Surface(face)->DynamicType()->Name()
// / IsKind(Geom_BSplineSurface) introspection in tests.
std::string face_surface_type_impl(const ShapeHandle &sh) {
    const TopoDS_Shape &s = require_shape(sh.topods(), "face_surface_type");
    TopoDS_Face face;
    if (s.ShapeType() == TopAbs_FACE) {
        face = TopoDS::Face(s);
    } else {
        TopExp_Explorer exp(s, TopAbs_FACE);
        if (!exp.More())
            throw std::runtime_error("face_surface_type: shape has no face");
        face = TopoDS::Face(exp.Current());
    }
    Handle(Geom_Surface) surf = BRep_Tool::Surface(face);
    if (surf.IsNull())
        return "unknown";
    const std::string name = surf->DynamicType()->Name();
    if (name == "Geom_Plane")
        return "plane";
    if (name == "Geom_CylindricalSurface")
        return "cylinder";
    if (name == "Geom_ConicalSurface")
        return "cone";
    if (name == "Geom_SphericalSurface")
        return "sphere";
    if (name == "Geom_ToroidalSurface")
        return "torus";
    if (name == "Geom_BSplineSurface")
        return "bspline";
    if (name == "Geom_BezierSurface")
        return "bezier";
    if (name == "Geom_SurfaceOfLinearExtrusion")
        return "linear_extrusion";
    if (name == "Geom_SurfaceOfRevolution")
        return "revolution";
    return name; // fall back to the raw OCCT class name
}

// True when the face's surface is geometrically a plane — INCLUDING a
// Geom_BSplineSurface that happens to be flat. OCC's ThruSections stores even
// the flat side/taper/cap panels of a loft as B-spline surfaces, so a
// surface-*type* check (face_surface_type == "plane") would misclassify them as
// curved. GeomLib_IsPlanarSurface probes the actual geometry (samples the
// surface, fits a plane) so only the genuinely-ruled corner-transition panels
// come back non-planar. Mirrors adapy's OccBackend.is_planar_face.
bool is_planar_face_impl(const ShapeHandle &sh, double tol) {
    const TopoDS_Shape &s = require_shape(sh.topods(), "is_planar_face");
    TopoDS_Face face;
    if (s.ShapeType() == TopAbs_FACE) {
        face = TopoDS::Face(s);
    } else {
        TopExp_Explorer exp(s, TopAbs_FACE);
        if (!exp.More())
            throw std::runtime_error("is_planar_face: shape has no face");
        face = TopoDS::Face(exp.Current());
    }
    Handle(Geom_Surface) surf = BRep_Tool::Surface(face);
    if (surf.IsNull())
        return false;
    // Short-circuit an explicit plane before running the geometric probe.
    if (Handle(Geom_Plane)::DownCast(surf) || surf->DynamicType()->Name() == std::string("Geom_Plane"))
        return true;
    return GeomLib_IsPlanarSurface(surf, tol).IsPlanar();
}

// Sub-shape lists — boundary crosses once, not per element.
std::vector<ShapeHandle> faces_impl(const ShapeHandle &sh) {
    std::vector<ShapeHandle> out;
    for (TopExp_Explorer exp(sh.topods(), TopAbs_FACE); exp.More(); exp.Next()) {
        out.emplace_back(exp.Current());
    }
    return out;
}

std::vector<ShapeHandle> solids_impl(const ShapeHandle &sh) {
    std::vector<ShapeHandle> out;
    for (TopExp_Explorer exp(sh.topods(), TopAbs_SOLID); exp.More(); exp.Next()) {
        out.emplace_back(exp.Current());
    }
    return out;
}

// Every (unique) edge sub-shape, in first-encounter order. MapShapes keys on
// TopoDS_Shape::IsSame -- TShape AND Location, orientation-insensitive -- so an
// edge incident to N faces is reported once, while an edge instanced at several
// placements (a prism's top rail is its base rail at another Location) stays
// distinct. A bare TopExp_Explorer here returned the incidences instead: a box
// came back with 24 entries for its 12 edges, and any consumer collapsing those
// on a placement-blind identity dropped the located copies outright. Matches
// pythonocc's TopologyExplorer.edges().
std::vector<ShapeHandle> edges_impl(const ShapeHandle &sh) {
    std::vector<ShapeHandle> out;
    TopTools_IndexedMapOfShape emap;
    TopExp::MapShapes(sh.topods(), TopAbs_EDGE, emap);
    out.reserve(static_cast<size_t>(emap.Extent()));
    for (Standard_Integer i = 1; i <= emap.Extent(); ++i) {
        out.emplace_back(emap(i));
    }
    return out;
}

// Reverse bridge: expose the address of the wrapped OCCT TopoDS_Shape so an
// ABI-compatible OCCT consumer (e.g. gmsh's importShapesNativePointer, same
// OCCT 7.9.x) can read it — mirrors pythonocc's int(shape.this). The pointer
// is valid only while this ShapeHandle is alive.
uintptr_t to_topods_pointer_impl(const ShapeHandle &sh) {
    return reinterpret_cast<uintptr_t>(&sh.topods());
}

// Every (unique) vertex coordinate as one list — the per-vertex loop stays in
// the backend. MapShapes deduplicates shared vertices (matches pythonocc's
// TopologyExplorer.vertices()).
std::vector<std::array<double, 3>> vertex_points_impl(const ShapeHandle &sh) {
    std::vector<std::array<double, 3>> out;
    TopTools_IndexedMapOfShape vmap;
    TopExp::MapShapes(sh.topods(), TopAbs_VERTEX, vmap);
    for (Standard_Integer i = 1; i <= vmap.Extent(); ++i) {
        const gp_Pnt p = BRep_Tool::Pnt(TopoDS::Vertex(vmap(i)));
        out.push_back({p.X(), p.Y(), p.Z()});
    }
    return out;
}

// ----------------------------------------------------------------------------
// Curve evaluation: exact points on an edge's 3D curve (BRepAdaptor_Curve, so
// lines, circles, ellipses, B-splines, offset curves alike), in the edge's own
// parameter space and with its Location applied. A degenerated edge (no 3D
// curve, e.g. a cone apex) evaluates to its vertex.
// ----------------------------------------------------------------------------

// The single edge `sh` is or holds; raises if it holds none or several.
static TopoDS_Edge single_edge(const ShapeHandle &sh, const char *what) {
    const TopoDS_Shape &s = require_shape(sh.topods(), what);
    if (s.ShapeType() == TopAbs_EDGE)
        return TopoDS::Edge(s);
    TopTools_IndexedMapOfShape emap;
    TopExp::MapShapes(s, TopAbs_EDGE, emap);
    if (emap.Extent() != 1)
        throw std::invalid_argument(std::string(what) + ": expected one edge, the shape holds " +
                                    std::to_string(emap.Extent()));
    return TopoDS::Edge(emap(1));
}

static std::array<double, 3> edge_vertex_point(const TopoDS_Edge &e) {
    TopoDS_Vertex v0, v1;
    TopExp::Vertices(e, v0, v1);
    const gp_Pnt p = v0.IsNull() ? gp_Pnt() : BRep_Tool::Pnt(v0);
    return {p.X(), p.Y(), p.Z()};
}

static std::vector<std::array<double, 3>> edge_eval(const TopoDS_Edge &e, const std::vector<double> &params) {
    std::vector<std::array<double, 3>> out;
    out.reserve(params.size());
    if (BRep_Tool::Degenerated(e)) {
        out.assign(params.size(), edge_vertex_point(e));
        return out;
    }
    BRepAdaptor_Curve c(e);
    for (double u : params) {
        const gp_Pnt p = c.Value(u);
        out.push_back({p.X(), p.Y(), p.Z()});
    }
    return out;
}

static std::vector<double> edge_steps(const TopoDS_Edge &e, int n) {
    double u0 = 0.0, u1 = 0.0;
    if (!BRep_Tool::Degenerated(e)) {
        BRepAdaptor_Curve c(e);
        u0 = c.FirstParameter();
        u1 = c.LastParameter();
    }
    std::vector<double> us(static_cast<size_t>(n));
    const int div = std::max(n - 1, 1);
    for (int k = 0; k < n; ++k)
        us[static_cast<size_t>(k)] = (k == n - 1 && n > 1) ? u1 : u0 + (u1 - u0) * k / div;
    return us;
}

std::pair<double, double> edge_parameter_range_impl(const ShapeHandle &sh) {
    const TopoDS_Edge e = single_edge(sh, "edge_parameter_range");
    if (BRep_Tool::Degenerated(e))
        return {0.0, 0.0};
    BRepAdaptor_Curve c(e);
    return {c.FirstParameter(), c.LastParameter()};
}

std::vector<std::array<double, 3>> edge_values_impl(const ShapeHandle &sh, const std::vector<double> &params) {
    return edge_eval(single_edge(sh, "edge_values"), params);
}

std::vector<std::vector<std::array<double, 3>>> edge_samples_impl(const ShapeHandle &sh, int n) {
    if (n < 1)
        throw std::invalid_argument("edge_samples: n must be >= 1");
    std::vector<std::vector<std::array<double, 3>>> out;
    TopTools_IndexedMapOfShape emap;
    TopExp::MapShapes(sh.topods(), TopAbs_EDGE, emap);
    out.reserve(static_cast<size_t>(emap.Extent()));
    for (Standard_Integer i = 1; i <= emap.Extent(); ++i) {
        const TopoDS_Edge e = TopoDS::Edge(emap(i));
        out.push_back(edge_eval(e, edge_steps(e, n)));
    }
    return out;
}

// ----------------------------------------------------------------------------
// Topology-kernel ops — the non-manifold core: build solids from a face soup,
// non-manifold merge keeping shared internal faces, free-face (envelope)
// extraction, point-in-solid classification, centre of mass. Native OCCT
// (BOPAlgo / BRepClass3d / BRepGProp), no pythonocc — mirrors adapy's
// OccBackend so both backends agree.
// ----------------------------------------------------------------------------

// Sew a set of faces into a single shell (BRepBuilderAPI_Sewing). Unlike
// make_volumes_from_faces (which partitions space into solids and only suits a
// watertight face soup), this preserves an OPEN surface model as one connected
// shell handle — the IfcShellBasedSurfaceModel / open-shell case where the
// faces are b-spline AdvancedFaces that don't bound a volume. Returns whatever
// the sewer yields (a shell, or a compound of shells/faces if disjoint).
ShapeHandle sew_faces_impl(const std::vector<ShapeHandle> &faces, double tolerance) {
    // BRepBuilderAPI_Sewing's candidate matching is quadratic in the number of
    // free edges, with per-candidate B-spline curve evaluation — a single-body
    // shell of ~5k spline faces takes >10 min single-threaded.
    // Sewing only stitches shared edges (connectivity); tessellation, entity
    // counting and B-rep export all work face-per-face. Above the cap, return a
    // plain compound of the faces instead of sewing. ADACPP_SEW_MAX_FACES overrides.
    size_t sew_max = 1000;
    if (const char *env = std::getenv("ADACPP_SEW_MAX_FACES"))
        sew_max = (size_t) std::strtoul(env, nullptr, 10);
    size_t n_valid = 0;
    for (const auto &f : faces)
        if (!f.topods().IsNull())
            ++n_valid;
    if (n_valid == 0)
        throw std::runtime_error("sew_faces: no faces");
    if (n_valid > sew_max) {
        TopoDS_Compound comp;
        BRep_Builder builder;
        builder.MakeCompound(comp);
        for (const auto &f : faces)
            if (!f.topods().IsNull())
                builder.Add(comp, f.topods());
        return ShapeHandle(comp);
    }
    BRepBuilderAPI_Sewing sewer(tolerance > 0.0 ? tolerance : 1e-6);
    for (const auto &f : faces) {
        const TopoDS_Shape s = f.topods();
        if (s.IsNull())
            continue;
        sewer.Add(s);
    }
    sewer.Perform();
    const TopoDS_Shape sewn = sewer.SewedShape();
    if (sewn.IsNull())
        throw std::runtime_error("sew_faces: sewing produced a null shape");
    return ShapeHandle(sewn);
}

// replace_face_plane(s): (new solid, report dict). See replace_face_plane.h.
std::pair<ShapeHandle, nb::dict> replace_face_planes_impl(const ShapeHandle &sh,
                                                          const std::vector<adacpp::rfp::FaceMove> &moves, double tol,
                                                          double max_tol) {
    const adacpp::rfp::Result r = adacpp::rfp::replace_face_planes(sh.topods(), moves, tol, max_tol);
    nb::dict d;
    d["volume_before"] = r.volume_before;
    d["volume_after"] = r.volume_after;
    d["volume_change"] = r.volume_after - r.volume_before;
    d["max_vertex_shift"] = r.max_vertex_shift;
    d["max_plane_deviation"] = r.max_plane_deviation;
    d["max_tolerance"] = r.max_tolerance;
    d["n_faces"] = r.n_faces;
    d["n_moved_faces"] = r.n_moved_faces;
    d["n_changed_edges"] = r.n_changed_edges;
    d["n_moved_vertices"] = r.n_moved_vertices;
    d["valid"] = true;
    return {ShapeHandle(r.shape), d};
}

std::pair<ShapeHandle, nb::dict> replace_face_plane_impl(const ShapeHandle &sh, const std::vector<int> &faces,
                                                         const std::array<double, 3> &origin,
                                                         const std::array<double, 3> &normal, double tol,
                                                         double max_tol) {
    std::vector<adacpp::rfp::FaceMove> moves;
    for (int f : faces)
        moves.push_back({f, origin, normal});
    return replace_face_planes_impl(sh, moves, tol, max_tol);
}

std::pair<ShapeHandle, nb::dict>
replace_face_planes_py(const ShapeHandle &sh,
                       const std::vector<std::tuple<int, std::array<double, 3>, std::array<double, 3>>> &moves,
                       double tol, double max_tol) {
    std::vector<adacpp::rfp::FaceMove> mv;
    for (const auto &[f, o, n] : moves)
        mv.push_back({f, o, n});
    return replace_face_planes_impl(sh, mv, tol, max_tol);
}

ShapeHandle sew_solid_impl(const std::vector<ShapeHandle> &faces, double tol) {
    std::vector<TopoDS_Shape> fs;
    for (const auto &f : faces)
        fs.push_back(f.topods());
    return ShapeHandle(adacpp::rfp::sew_solid(fs, tol));
}

std::vector<ShapeHandle> make_volumes_from_faces_impl(const std::vector<ShapeHandle> &faces, double tolerance) {
    BOPAlgo_MakerVolume mv;
    TopTools_ListOfShape args;
    for (const auto &f : faces)
        args.Append(f.topods());
    mv.SetArguments(args);
    mv.SetIntersect(Standard_True); // imprint the faces against each other first
    if (tolerance > 0.0)
        mv.SetFuzzyValue(tolerance);
    mv.Perform();
    if (mv.HasErrors())
        throw std::runtime_error("make_volumes_from_faces: BOPAlgo_MakerVolume reported errors");
    std::vector<ShapeHandle> out;
    for (TopExp_Explorer exp(mv.Shape(), TopAbs_SOLID); exp.More(); exp.Next())
        out.emplace_back(exp.Current());
    return out;
}

ShapeHandle non_manifold_merge_impl(const std::vector<ShapeHandle> &shapes, double tolerance, bool glue) {
    BOPAlgo_Builder builder;
    TopTools_ListOfShape args;
    for (const auto &s : shapes)
        args.Append(s.topods());
    builder.SetArguments(args);
    if (glue)
        builder.SetGlue(BOPAlgo_GlueShift); // coincident faces collapse to one shared face
    if (tolerance > 0.0)
        builder.SetFuzzyValue(tolerance);
    builder.SetToFillHistory(false); // only the shape is returned; see imprint_planar_faces_impl for what it costs
    builder.Perform();
    if (builder.HasErrors())
        throw std::runtime_error("non_manifold_merge: BOPAlgo_Builder reported errors");
    return ShapeHandle(builder.Shape());
}

// General-Fuse a set of planar outlines against each other and against
// `imprint_curves`, returning the merged topology as plain data.
//
// Unlike non_manifold_merge this reads the splits of each argument, which is what
// maps an input outline to the faces it became — the caller needs that to name
// the faces a plate resolves to. Imprint curves (beam axes) split a face along
// their line where they lie on it, and drop a vertex where they merely cross
// it; they survive the fuse as free edges and are deliberately not reported.
//
// The whole model is imprinted and extracted in one call: crossing the
// Python/C++ boundary per face or per edge would dominate the cost.
ImprintResult imprint_planar_faces_impl(const std::vector<std::vector<std::array<double, 3>>> &outlines,
                                        const std::vector<std::vector<std::array<double, 3>>> &imprint_curves,
                                        double tolerance, bool reuse_outline_edges) {
    ImprintResult out;
    if (outlines.empty())
        return out;

    auto mkface = [](const std::vector<std::array<double, 3>> &pts) {
        if (pts.size() < 3)
            throw std::runtime_error("imprint_planar_faces: an outline needs at least 3 points");
        BRepBuilderAPI_MakePolygon mp;
        for (const auto &p : pts)
            mp.Add(gp_Pnt(p[0], p[1], p[2]));
        mp.Close();
        return TopoDS::Face(BRepBuilderAPI_MakeFace(mp.Wire(), Standard_True).Face());
    };

    const double tol = tolerance > 0.0 ? tolerance : 1e-12;
    // One TopoDS_Edge per segment rather than a wire: BOPAlgo's history is
    // per-argument, and edges give a direct Modified(edge) -> split edges map,
    // which is what resolves a beam axis to the edges it became.
    auto mkedges = [&tol](const std::vector<std::array<double, 3>> &pts) {
        std::vector<TopoDS_Edge> out;
        for (std::size_t i = 0; i + 1 < pts.size(); ++i) {
            gp_Pnt a(pts[i][0], pts[i][1], pts[i][2]);
            gp_Pnt b(pts[i + 1][0], pts[i + 1][1], pts[i + 1][2]);
            if (a.Distance(b) <= tol)
                continue; // a zero-length segment would fail the edge build
            out.push_back(BRepBuilderAPI_MakeEdge(a, b).Edge());
        }
        return out;
    };

    std::vector<TopoDS_Face> inputs;
    inputs.reserve(outlines.size());
    for (const auto &o : outlines)
        inputs.push_back(mkface(o));

    // A curve segment that runs exactly along outline edges, corner to corner, adds nothing to the
    // fuse: those edges are already there, and the segment's ends are vertices already. As an
    // argument of its own it is the expensive case -- an edge overlapping other edges along its whole
    // length, which the fuse resolves pair by pair -- so such a segment is left out and reported as
    // the edges its outline edges became. (A stiffened deck whose beams follow the plate seams is
    // all such segments: with them as arguments the fuse took 5x as long as the plates alone.)
    //
    // "Exactly" is tighter than the fuse's own tolerance on purpose: a segment that only nearly
    // meets a corner would move the merged vertex, so it stays an argument and the fuse decides.
    struct OutlineEdge {
        gp_Pnt a, b;
        TopoDS_Edge edge;
    };
    std::vector<OutlineEdge> outline_edges;
    const double eps = std::min(tol, 1e-9);
    const double cell = 4.0 * eps;
    using CellKey = std::array<std::int64_t, 3>;
    struct CellHash {
        std::size_t operator()(const CellKey &k) const {
            std::size_t h = 1469598103934665603ull;
            for (std::int64_t v : k)
                h = (h ^ std::hash<std::int64_t>{}(v)) * 1099511628211ull;
            return h;
        }
    };
    // corner cell -> the outline edges that end there
    std::unordered_map<CellKey, std::vector<int>, CellHash> corner_edges;
    auto cell_of = [&](const gp_Pnt &p) {
        return CellKey{(std::int64_t) std::floor(p.X() / cell), (std::int64_t) std::floor(p.Y() / cell),
                       (std::int64_t) std::floor(p.Z() / cell)};
    };
    if (reuse_outline_edges && !imprint_curves.empty()) {
        for (const TopoDS_Face &f : inputs)
            for (TopExp_Explorer ex(f, TopAbs_EDGE); ex.More(); ex.Next()) {
                const TopoDS_Edge e = TopoDS::Edge(ex.Current());
                TopoDS_Vertex v0, v1;
                TopExp::Vertices(e, v0, v1);
                if (v0.IsNull() || v1.IsNull())
                    continue;
                const int k = (int) outline_edges.size();
                outline_edges.push_back({BRep_Tool::Pnt(v0), BRep_Tool::Pnt(v1), e});
                corner_edges[cell_of(outline_edges[k].a)].push_back(k);
                corner_edges[cell_of(outline_edges[k].b)].push_back(k);
            }
    }
    // The outline edges that end at `p`, as (edge, its other end).
    auto edges_at = [&](const gp_Pnt &p, std::vector<std::pair<int, gp_Pnt>> &found) {
        found.clear();
        const CellKey c = cell_of(p);
        for (std::int64_t dx = -1; dx <= 1; ++dx)
            for (std::int64_t dy = -1; dy <= 1; ++dy)
                for (std::int64_t dz = -1; dz <= 1; ++dz) {
                    auto it = corner_edges.find({c[0] + dx, c[1] + dy, c[2] + dz});
                    if (it == corner_edges.end())
                        continue;
                    for (int k : it->second) {
                        const OutlineEdge &oe = outline_edges[k];
                        if (oe.a.Distance(p) <= eps)
                            found.emplace_back(k, oe.b);
                        else if (oe.b.Distance(p) <= eps)
                            found.emplace_back(k, oe.a);
                    }
                }
    };
    // The chain of outline edges from `a` to `b` along the straight segment between them, or
    // empty when there is none. `longest` picks, at each corner, the edge that goes furthest.
    auto chain_along = [&](const gp_Pnt &a, const gp_Pnt &b, bool longest) {
        std::vector<int> chain;
        const gp_Vec ab(a, b);
        const double len = ab.Magnitude();
        std::vector<std::pair<int, gp_Pnt>> found;
        gp_Pnt at = a;
        double t_at = 0.0; // distance travelled from a
        while (b.Distance(at) > eps) {
            edges_at(at, found);
            int best = -1;
            double t_best = 0.0;
            gp_Pnt p_best;
            for (const auto &[k, other] : found) {
                const gp_Vec ao(a, other);
                const double t = ao.Dot(ab) / len;
                if (t <= t_at + eps || t > len + eps || ao.Crossed(ab).Magnitude() / len > eps)
                    continue; // not onward along the segment, or past its end, or off its line
                if (best < 0 || (longest ? t > t_best : t < t_best)) {
                    best = k;
                    t_best = t;
                    p_best = other;
                }
            }
            if (best < 0)
                return std::vector<int>{};
            chain.push_back(best);
            at = p_best;
            t_at = t_best;
        }
        return chain;
    };

    // Per curve, per segment: the argument edge it contributed, or the outline edges it runs along.
    struct Segment {
        TopoDS_Edge edge;       // null when `along` stands in for it
        std::vector<int> along; // indices into outline_edges
    };
    std::vector<std::vector<Segment>> curve_edges;
    std::vector<TopoDS_Edge> cutters;
    for (const auto &c : imprint_curves) {
        std::vector<Segment> segments;
        for (const TopoDS_Edge &e : mkedges(c)) {
            Segment seg;
            if (!outline_edges.empty()) {
                TopoDS_Vertex v0, v1;
                TopExp::Vertices(e, v0, v1);
                const gp_Pnt a = BRep_Tool::Pnt(v0), b = BRep_Tool::Pnt(v1);
                seg.along = chain_along(a, b, true);
                if (seg.along.empty())
                    seg.along = chain_along(a, b, false);
            }
            if (seg.along.empty()) {
                seg.edge = e;
                cutters.push_back(e);
            }
            segments.push_back(std::move(seg));
        }
        curve_edges.push_back(std::move(segments));
    }

    TopoDS_Shape res;
    BOPAlgo_Builder builder;
    const bool fused = inputs.size() + cutters.size() >= 2;
    if (!fused) {
        // General Fuse needs at least two arguments (it raises TooFewArguments
        // otherwise). A lone outline has nothing to imprint against.
        res = inputs[0];
    } else {
        TopTools_ListOfShape args;
        for (const auto &f : inputs)
            args.Append(f);
        for (const auto &w : cutters)
            args.Append(w);
        builder.SetArguments(args);
        if (tolerance > 0.0)
            builder.SetFuzzyValue(tolerance);
        builder.SetRunParallel(Standard_True);
        // The history also lists what each edge and face generated, by a search through all edge-edge and
        // edge-face contacts for each of them: quadratic in the number of plates. Images() has the splits.
        builder.SetToFillHistory(false);
        builder.Perform();
        if (builder.HasErrors())
            throw std::runtime_error("imprint_planar_faces: BOPAlgo_Builder reported errors");
        res = builder.Shape();
    }

    // Index the unique sub-shapes. The map's hasher keys on TShape+Location and
    // ignores orientation, so a FORWARD and a REVERSED use of the same edge
    // collapse to one index — exactly the sharing we want.
    //
    // Index the whole result, faces and free edges alike: an imprint curve with
    // no face under it survives as a free edge, and the caller still needs
    // geometry for it (carried as a wire body). Which is which -> free_edges.
    TopTools_IndexedMapOfShape fmap, vmap, emap;
    TopExp::MapShapes(res, TopAbs_FACE, fmap);
    TopExp::MapShapes(res, TopAbs_VERTEX, vmap);
    TopExp::MapShapes(res, TopAbs_EDGE, emap);

    TopTools_IndexedDataMapOfShapeListOfShape edge_faces;
    TopExp::MapShapesAndAncestors(res, TopAbs_EDGE, TopAbs_FACE, edge_faces);
    for (int i = 1; i <= emap.Extent(); ++i) {
        const TopoDS_Shape &e = emap.FindKey(i);
        if (!edge_faces.Contains(e) || edge_faces.FindFromKey(e).IsEmpty())
            out.free_edges.push_back(i - 1);
    }

    out.vertices.reserve(vmap.Extent());
    for (int i = 1; i <= vmap.Extent(); ++i) {
        gp_Pnt p = BRep_Tool::Pnt(TopoDS::Vertex(vmap.FindKey(i)));
        out.vertices.push_back({p.X(), p.Y(), p.Z()});
    }

    out.edges.reserve(emap.Extent());
    for (int i = 1; i <= emap.Extent(); ++i) {
        TopoDS_Edge e = TopoDS::Edge(emap.FindKey(i).Oriented(TopAbs_FORWARD));
        ImprintedEdge rec;
        rec.start = vmap.FindIndex(TopExp::FirstVertex(e, Standard_True)) - 1;
        rec.end = vmap.FindIndex(TopExp::LastVertex(e, Standard_True)) - 1;
        out.edges.push_back(rec);
    }

    out.faces.reserve(fmap.Extent());
    for (int i = 1; i <= fmap.Extent(); ++i) {
        TopoDS_Face f = TopoDS::Face(fmap.FindKey(i));
        BRepAdaptor_Surface surf(f, Standard_True);
        if (surf.GetType() != GeomAbs_Plane)
            throw std::runtime_error("imprint_planar_faces: result contains a non-planar face");
        gp_Pln pln = surf.Plane();
        gp_Pnt loc = pln.Location();
        gp_Dir ax = pln.Axis().Direction();
        gp_Dir xd = pln.XAxis().Direction();

        ImprintedFace rec;
        rec.origin = {loc.X(), loc.Y(), loc.Z()};
        rec.normal = {ax.X(), ax.Y(), ax.Z()};
        rec.ref_direction = {xd.X(), xd.Y(), xd.Z()};
        // A REVERSED face's true outward normal is the opposite of its
        // surface's; flipping here keeps every loop below wound
        // counter-clockwise about the normal we report.
        if (f.Orientation() == TopAbs_REVERSED)
            rec.normal = {-rec.normal[0], -rec.normal[1], -rec.normal[2]};

        TopoDS_Wire outer = BRepTools::OuterWire(f);
        std::vector<TopoDS_Wire> wires;
        for (TopExp_Explorer wexp(f, TopAbs_WIRE); wexp.More(); wexp.Next())
            wires.push_back(TopoDS::Wire(wexp.Current()));
        std::stable_sort(wires.begin(), wires.end(), [&outer](const TopoDS_Wire &a, const TopoDS_Wire &b) {
            return a.IsSame(outer) && !b.IsSame(outer); // outer loop first
        });

        for (const auto &w : wires) {
            std::vector<std::pair<int, bool>> loop;
            for (BRepTools_WireExplorer we(w, f); we.More(); we.Next()) {
                const TopoDS_Edge &edge = we.Current();
                loop.emplace_back(emap.FindIndex(edge) - 1, edge.Orientation() == TopAbs_FORWARD);
            }
            rec.loops.push_back(std::move(loop));
        }
        out.faces.push_back(std::move(rec));
    }

    // The result sub-shapes an argument became, as indices into `index_map`.
    // Only ones present in the map count: an imprint curve with no face under it
    // survives as a free edge, which bounds nothing and is deliberately absent.
    auto history = [&](const TopoDS_Shape &shape, const TopTools_IndexedMapOfShape &index_map) {
        std::vector<int> got;
        if (const TopTools_ListOfShape *splits = builder.Images().Seek(shape)) // none when nothing was fused
            for (TopTools_ListOfShape::Iterator it(*splits); it.More(); it.Next())
                if (index_map.Contains(it.Value()))
                    got.push_back(index_map.FindIndex(it.Value()) - 1);
        if (got.empty() && index_map.Contains(shape))
            got.push_back(index_map.FindIndex(shape) - 1); // untouched: passes through as itself
        return got;
    };
    out.sources.reserve(inputs.size());
    for (const auto &f : inputs)
        out.sources.push_back(history(f, fmap));

    out.curve_sources.reserve(curve_edges.size());
    for (const auto &segments : curve_edges) {
        std::vector<int> got;
        auto add = [&](const TopoDS_Edge &e) {
            for (int idx : history(e, emap))
                if (std::find(got.begin(), got.end(), idx) == got.end())
                    got.push_back(idx);
        };
        for (const Segment &seg : segments) {
            if (!seg.edge.IsNull())
                add(seg.edge);
            for (int k : seg.along)
                add(outline_edges[k].edge);
        }
        out.curve_sources.push_back(std::move(got));
    }
    return out;
}

// Fit a B-spline surface through an (nu x nv) point grid and return it as a
// bounded face. Approximation first (bounded control net, small output); if its
// worst node deviation exceeds tol, interpolation instead, which passes through
// every node at the cost of size. Empty on a degenerate grid, a fit that does
// not converge, or one that converges too far from the input.
std::optional<ShapeHandle> fit_bspline_face_from_grid_impl(const std::vector<std::vector<std::array<double, 3>>> &grid,
                                                           double tol) {
    const int nu = (int) grid.size();
    if (nu < 2)
        return std::nullopt;
    const int nv = (int) grid[0].size();
    if (nv < 2)
        return std::nullopt;
    for (const auto &row : grid)
        if ((int) row.size() != nv)
            return std::nullopt; // ragged: not a grid

    TColgp_Array2OfPnt arr(1, nu, 1, nv);
    for (int i = 0; i < nu; ++i)
        for (int j = 0; j < nv; ++j)
            arr.SetValue(i + 1, j + 1, gp_Pnt(grid[i][j][0], grid[i][j][1], grid[i][j][2]));

    auto worst_deviation = [&](const Handle(Geom_BSplineSurface) &surf) {
        double worst = 0.0;
        for (int i = 0; i < nu; ++i)
            for (int j = 0; j < nv; ++j) {
                GeomAPI_ProjectPointOnSurf proj(gp_Pnt(grid[i][j][0], grid[i][j][1], grid[i][j][2]), surf);
                if (proj.NbPoints() == 0)
                    return std::numeric_limits<double>::infinity();
                worst = std::max(worst, proj.LowerDistance());
            }
        return worst;
    };

    for (int pass = 0; pass < 2; ++pass) {
        Handle(Geom_BSplineSurface) surf;
        try {
            if (pass == 0) {
                GeomAPI_PointsToBSplineSurface algo(arr, 3, 8, GeomAbs_C2, std::max(tol, 1e-7));
                if (algo.IsDone())
                    surf = algo.Surface();
            } else {
                GeomAPI_PointsToBSplineSurface algo(arr);
                if (algo.IsDone())
                    surf = algo.Surface();
            }
        } catch (const Standard_Failure &) {
            continue; // a grid the fitter rejects outright
        }
        if (surf.IsNull() || worst_deviation(surf) > tol)
            continue;
        BRepBuilderAPI_MakeFace mk(surf, 1e-6);
        if (!mk.IsDone())
            continue;
        return ShapeHandle(mk.Face());
    }
    return std::nullopt;
}

// Curved-face imprint. The planar imprint above authors faces from point loops,
// which cannot describe a curved plate, so this takes faces already built from
// their surface and pcurves and splits each along the curves touching it.
// Callers keep the surface-schema marshalling they already do in both directions.

struct CurvedImprintResult {
    // sub_faces[i] = the faces input face i became. EMPTY means NOT IMPRINTED --
    // no curve touched it, or the fuse declined -- and the caller must author it
    // whole. It never means "the face vanished".
    std::vector<std::vector<ShapeHandle>> sub_faces;
    // curve_edges[j] = one (sx, sy, sz, ex, ey, ez) per face-bounding edge that
    // imprint curve j became. Flat rather than a pair-of-points struct so the
    // binding stays plain numbers.
    std::vector<std::vector<std::array<double, 6>>> curve_edges;
    // Why faces came back whole, for the caller to log. Silence here would make
    // "nothing was imprinted" and "everything failed" look identical.
    int n_split = 0;
    int n_errored = 0;
    int n_invalid = 0;
};

namespace {

// Axis-aligned bounds of a point list, padded by `m`.
struct Box6 {
    double lo[3]{0, 0, 0}, hi[3]{0, 0, 0};
    bool empty = true;
};

Box6 box_of_points(const std::vector<std::array<double, 3>> &pts) {
    Box6 b;
    for (const auto &p : pts) {
        for (int c = 0; c < 3; ++c) {
            if (b.empty || p[c] < b.lo[c])
                b.lo[c] = p[c];
            if (b.empty || p[c] > b.hi[c])
                b.hi[c] = p[c];
        }
        b.empty = false;
    }
    return b;
}

bool boxes_overlap(const Box6 &a, const Box6 &b, double m) {
    if (a.empty || b.empty)
        return false;
    for (int c = 0; c < 3; ++c)
        if (a.lo[c] > b.hi[c] + m || b.lo[c] > a.hi[c] + m)
            return false;
    return true;
}

Box6 box_of_shape(const TopoDS_Shape &s) {
    Box6 b;
    Bnd_Box bb;
    BRepBndLib::Add(s, bb);
    if (bb.IsVoid())
        return b;
    bb.Get(b.lo[0], b.lo[1], b.lo[2], b.hi[0], b.hi[1], b.hi[2]);
    b.empty = false;
    return b;
}

} // namespace

CurvedImprintResult imprint_advanced_faces_impl(const std::vector<ShapeHandle> &faces,
                                                const std::vector<std::vector<std::array<double, 3>>> &imprint_curves,
                                                double tolerance) {
    CurvedImprintResult out;
    out.sub_faces.resize(faces.size());
    out.curve_edges.resize(imprint_curves.size());
    if (faces.empty() || imprint_curves.empty())
        return out;

    const double tol = tolerance > 0.0 ? tolerance : 1e-12;

    // One edge per segment, not a wire: BOPAlgo's history is per-argument, so
    // edges give a direct Modified(edge) -> split edges map, which is what
    // resolves a curve to the edges it became.
    struct Cutter {
        std::size_t curve;
        std::vector<TopoDS_Edge> edges;
        Box6 box;
    };
    std::vector<Cutter> cutters;
    for (std::size_t j = 0; j < imprint_curves.size(); ++j) {
        const auto &pts = imprint_curves[j];
        if (pts.size() < 2)
            continue;
        Cutter c;
        c.curve = j;
        c.box = box_of_points(pts);
        for (std::size_t i = 0; i + 1 < pts.size(); ++i) {
            gp_Pnt a(pts[i][0], pts[i][1], pts[i][2]);
            gp_Pnt b(pts[i + 1][0], pts[i + 1][1], pts[i + 1][2]);
            if (a.Distance(b) <= tol)
                continue; // a zero-length segment would fail the edge build
            c.edges.push_back(BRepBuilderAPI_MakeEdge(a, b).Edge());
        }
        if (!c.edges.empty())
            cutters.push_back(std::move(c));
    }
    if (cutters.empty())
        return out;

    // Generous enough that a curve grazing a plate edge still pairs with it; the
    // fuse decides the real answer, this only avoids fusing every face against
    // every curve.
    const double margin = std::max(tolerance, 1e-6) * 10.0 + 1e-3;

    for (std::size_t i = 0; i < faces.size(); ++i) {
        const TopoDS_Shape &shape = faces[i].topods();
        if (shape.IsNull() || shape.ShapeType() != TopAbs_FACE)
            continue;
        const TopoDS_Face face = TopoDS::Face(shape);

        const Box6 fbox = box_of_shape(face);
        std::vector<const Cutter *> touching;
        for (const Cutter &c : cutters)
            if (boxes_overlap(fbox, c.box, margin))
                touching.push_back(&c);
        if (touching.empty())
            continue; // nothing touches this face; author it as-is

        // An invalid face would take the General Fuse down with it rather than
        // fail, so this check is load-bearing, not defensive.
        if (!BRepCheck_Analyzer(face).IsValid()) {
            ++out.n_invalid;
            continue;
        }

        TopTools_ListOfShape args;
        args.Append(face);
        for (const Cutter *c : touching)
            for (const TopoDS_Edge &e : c->edges)
                args.Append(e);

        BOPAlgo_Builder builder;
        builder.SetArguments(args);
        if (tolerance > 0.0)
            builder.SetFuzzyValue(tolerance);
        builder.Perform();
        if (builder.HasErrors()) {
            ++out.n_errored;
            continue;
        }
        const TopoDS_Shape res = builder.Shape();

        std::vector<TopoDS_Face> subs;
        const TopTools_ListOfShape &mods = builder.Modified(face);
        if (!mods.IsEmpty()) {
            for (TopTools_ListOfShape::Iterator it(mods); it.More(); it.Next())
                subs.push_back(TopoDS::Face(it.Value()));
        } else if (!builder.IsDeleted(face)) {
            subs.push_back(face);
        }
        // One piece means no curve actually cut it -- it crossed at a point, or
        // missed. Leave it whole so its authored edge parameters survive intact.
        if (subs.size() <= 1)
            continue;

        std::vector<ShapeHandle> converted;
        bool ok = true;
        for (const TopoDS_Face &sf : subs) {
            if (!BRepCheck_Analyzer(sf).IsValid()) {
                ok = false;
                break;
            }
            converted.emplace_back(sf);
        }
        // All or nothing: a face split into pieces one of which is invalid would
        // export as a plate with a hole in it, which is worse than not splitting.
        if (!ok)
            continue;
        out.sub_faces[i] = std::move(converted);
        ++out.n_split;

        // Which edges each curve became, keeping only those that bound a face in
        // the result: a segment that fell outside the plate is not part of it.
        TopTools_IndexedDataMapOfShapeListOfShape edge_faces;
        TopExp::MapShapesAndAncestors(res, TopAbs_EDGE, TopAbs_FACE, edge_faces);
        for (const Cutter *c : touching) {
            std::set<std::array<long long, 6>> seen;
            for (const TopoDS_Edge &cutter : c->edges) {
                std::vector<TopoDS_Shape> result_edges;
                const TopTools_ListOfShape &cmods = builder.Modified(cutter);
                if (!cmods.IsEmpty()) {
                    for (TopTools_ListOfShape::Iterator it(cmods); it.More(); it.Next())
                        result_edges.push_back(it.Value());
                } else {
                    result_edges.push_back(cutter);
                }
                for (const TopoDS_Shape &re : result_edges) {
                    if (!edge_faces.Contains(re) || edge_faces.FindFromKey(re).IsEmpty())
                        continue;
                    const TopoDS_Edge e = TopoDS::Edge(re);
                    const TopoDS_Vertex v0 = TopExp::FirstVertex(e, Standard_True);
                    const TopoDS_Vertex v1 = TopExp::LastVertex(e, Standard_True);
                    if (v0.IsNull() || v1.IsNull())
                        continue;
                    const gp_Pnt p0 = BRep_Tool::Pnt(v0);
                    const gp_Pnt p1 = BRep_Tool::Pnt(v1);
                    // Dedup on rounded endpoints: the same physical edge reaches
                    // here once per cutter segment that produced it.
                    auto q = [](double v) { return (long long) std::llround(v * 1e6); };
                    std::array<long long, 6> key{q(p0.X()), q(p0.Y()), q(p0.Z()), q(p1.X()), q(p1.Y()), q(p1.Z())};
                    if (!seen.insert(key).second)
                        continue;
                    out.curve_edges[c->curve].push_back({p0.X(), p0.Y(), p0.Z(), p1.X(), p1.Y(), p1.Z()});
                }
            }
        }
    }

    return out;
}

// Faithful port of topologic's Topology::Merge over solids: general-fuse the
// solids with BOPAlgo_CellsBuilder, take each operand's region into the result
// (AddToResult) and MakeContainers() to assemble the non-manifold CellComplex —
// each input solid survives as a cell and every interface becomes one shared
// face. Mirrors adapy's OccBackend.merge_cells (unlike make_volumes_from_faces,
// which rebuilds minimal volumes from a face soup and loses operand identity).
std::vector<ShapeHandle> merge_cells_impl(const std::vector<ShapeHandle> &solids, double tolerance) {
    if (solids.empty())
        return {};
    BOPAlgo_CellsBuilder cb;
    TopTools_ListOfShape args;
    for (const auto &s : solids)
        args.Append(s.topods());
    cb.SetArguments(args);
    if (tolerance > 0.0)
        cb.SetFuzzyValue(tolerance);
    cb.Perform();
    if (cb.HasErrors())
        throw std::runtime_error("merge_cells: BOPAlgo_CellsBuilder reported errors");
    for (const auto &s : solids) {
        TopTools_ListOfShape take;
        take.Append(s.topods());
        TopTools_ListOfShape avoid;
        cb.AddToResult(take, avoid);
    }
    cb.MakeContainers();
    std::vector<ShapeHandle> out;
    for (TopExp_Explorer exp(cb.Shape(), TopAbs_SOLID); exp.More(); exp.Next())
        out.emplace_back(exp.Current());
    return out;
}

// Orientation-independent topological identity, matching TopoDS_Shape::IsSame:
// TShape AND Location, orientation excluded. A face shared by two cells of a
// non-manifold complex is the same TShape at the same place referenced twice with
// opposite orientation, so it hashes equal here, while a LOCATED copy -- a prism's
// top face is its base face instanced at the extrusion height -- is a different
// face and hashes differently.
//
// This was the bare TShape pointer, on the reasoning that CellsBuilder/MakerVolume
// never instance one TShape at multiple placements. True of the cell-graph case it
// was written for, but `face_id` is a general verb: on a prism it gave 5 distinct
// ids for 6 faces, and adapy's OccBackend.face_id -- which this is supposed to
// mirror -- has always hashed (TShape, Location). std::hash<TopoDS_Shape> is that
// pair, so the two backends now answer the verb identically.
int64_t face_id_impl(const ShapeHandle &h) {
    return static_cast<int64_t>(std::hash<TopoDS_Shape>{}(h.topods()));
}

// Faces owned by exactly one solid — the outer envelope. Map FACE→SOLID
// ancestors over a compound of the cells and keep the single-owner faces.
std::vector<ShapeHandle> free_faces_impl(const std::vector<ShapeHandle> &solids) {
    BRep_Builder bld;
    TopoDS_Compound comp;
    bld.MakeCompound(comp);
    for (size_t i = 0; i < solids.size(); ++i)
        bld.Add(comp, require_shape(solids[i].topods(), "free_faces", i));
    TopTools_IndexedDataMapOfShapeListOfShape amap;
    TopExp::MapShapesAndAncestors(comp, TopAbs_FACE, TopAbs_SOLID, amap);
    std::vector<ShapeHandle> out;
    for (Standard_Integer i = 1; i <= amap.Extent(); ++i) {
        if (amap.FindFromIndex(i).Extent() == 1)
            out.emplace_back(amap.FindKey(i));
    }
    return out;
}

// Point-in-solid classification. Returns OCCT TopAbs_State as an int:
// IN=0, OUT=1, ON=2, UNKNOWN=3 (adapy's AdacppBackend maps it to Containment).
int point_in_solid_impl(const ShapeHandle &solid, const std::array<double, 3> &pt, double tolerance) {
    BRepClass3d_SolidClassifier clf(solid.topods());
    clf.Perform(gp_Pnt(pt[0], pt[1], pt[2]), tolerance);
    switch (clf.State()) {
    case TopAbs_IN:
        return 0;
    case TopAbs_OUT:
        return 1;
    case TopAbs_ON:
        return 2;
    default:
        return 3;
    }
}

std::array<double, 3> center_of_mass_impl(const ShapeHandle &sh) {
    const TopoDS_Shape &s = require_shape(sh.topods(), "center_of_mass");
    GProp_GProps props;
    const TopAbs_ShapeEnum st = s.ShapeType();
    if (st == TopAbs_SOLID || st == TopAbs_COMPSOLID || st == TopAbs_COMPOUND)
        BRepGProp::VolumeProperties(s, props);
    else if (st == TopAbs_SHELL || st == TopAbs_FACE)
        BRepGProp::SurfaceProperties(s, props);
    else
        BRepGProp::LinearProperties(s, props);
    const gp_Pnt c = props.CentreOfMass();
    return {c.X(), c.Y(), c.Z()};
}

std::vector<ShapeHandle> shells_impl(const ShapeHandle &sh) {
    std::vector<ShapeHandle> out;
    for (TopExp_Explorer exp(sh.topods(), TopAbs_SHELL); exp.More(); exp.Next())
        out.emplace_back(exp.Current());
    return out;
}

std::vector<ShapeHandle> wires_impl(const ShapeHandle &sh) {
    std::vector<ShapeHandle> out;
    for (TopExp_Explorer exp(sh.topods(), TopAbs_WIRE); exp.More(); exp.Next())
        out.emplace_back(exp.Current());
    return out;
}

// Ordered boundary vertices. For a FACE, walk its outer wire; for a WIRE, walk
// it directly. BRepTools_WireExplorer yields them in connection order (unlike
// vertex_points, which is unordered) — needed to rebuild a face as a polygon.
// Merge adjacent same-surface (coplanar) faces into single faces. On real
// geometry a cell wall is often split into several coplanar faces; unifying
// makes it one face so shared-face matching between adjacent cells is robust.
ShapeHandle unify_coplanar_faces_impl(const ShapeHandle &sh) {
    ShapeUpgrade_UnifySameDomain unify(sh.topods(), Standard_True, Standard_True, Standard_False);
    unify.Build();
    return ShapeHandle(unify.Shape());
}

std::vector<std::array<double, 3>> wire_points_impl(const ShapeHandle &sh) {
    const TopoDS_Shape &s = require_shape(sh.topods(), "wire_points");
    TopoDS_Wire wire;
    if (s.ShapeType() == TopAbs_FACE)
        wire = BRepTools::OuterWire(TopoDS::Face(s));
    else
        wire = TopoDS::Wire(s);
    std::vector<std::array<double, 3>> out;
    for (BRepTools_WireExplorer exp(wire); exp.More(); exp.Next()) {
        const gp_Pnt p = BRep_Tool::Pnt(exp.CurrentVertex());
        out.push_back({p.X(), p.Y(), p.Z()});
    }
    return out;
}

// ----------------------------------------------------------------------------
// Placement-aware primitive builders — direct ports of adapy's
// ada.occ.geom.solids.make_*_from_geom (same OCCT calls → identical shapes),
// so AdacppBackend.build() can construct ada.geom primitives natively without
// any pythonocc dependency. location/axis/ref_dir come from the geometry's
// Axis2Placement3D.
// ----------------------------------------------------------------------------

ShapeHandle build_box_impl(std::array<double, 3> loc, std::array<double, 3> axis, std::array<double, 3> ref_dir,
                           double dx, double dy, double dz) {
    const gp_Ax2 ax2(gp_Pnt(loc[0], loc[1], loc[2]), gp_Dir(axis[0], axis[1], axis[2]),
                     gp_Dir(ref_dir[0], ref_dir[1], ref_dir[2]));
    return ShapeHandle(BRepPrimAPI_MakeBox(ax2, dx, dy, dz).Shape());
}

ShapeHandle build_cylinder_impl(std::array<double, 3> loc, std::array<double, 3> axis, double radius, double height) {
    const gp_Ax2 ax2(gp_Pnt(loc[0], loc[1], loc[2]), gp_Dir(axis[0], axis[1], axis[2]));
    return ShapeHandle(BRepPrimAPI_MakeCylinder(ax2, radius, height).Shape());
}

ShapeHandle build_sphere_impl(std::array<double, 3> center, double radius) {
    return ShapeHandle(BRepPrimAPI_MakeSphere(gp_Pnt(center[0], center[1], center[2]), radius).Shape());
}

// Polyline wire through a list of 3D points (consecutive straight edges) —
// e.g. a beam's centre-line for line/edge FEM meshing.
ShapeHandle make_wire_impl(const std::vector<std::array<double, 3>> &pts) {
    if (pts.size() < 2) {
        throw std::runtime_error("make_wire: need at least 2 points");
    }
    BRepBuilderAPI_MakeWire wm;
    for (std::size_t i = 0; i + 1 < pts.size(); ++i) {
        wm.Add(BRepBuilderAPI_MakeEdge(gp_Pnt(pts[i][0], pts[i][1], pts[i][2]),
                                       gp_Pnt(pts[i + 1][0], pts[i + 1][1], pts[i + 1][2]))
                   .Edge());
    }
    wm.Build();
    return ShapeHandle(wm.Wire());
}

ShapeHandle build_cone_impl(std::array<double, 3> loc, std::array<double, 3> axis, double bottom_radius,
                            double height) {
    const gp_Ax2 ax2(gp_Pnt(loc[0], loc[1], loc[2]), gp_Dir(axis[0], axis[1], axis[2]));
    return ShapeHandle(BRepPrimAPI_MakeCone(ax2, bottom_radius, 0.0, height).Shape());
}

using RecordAt = adacpp::edge_record::At; // where a record stands in the arguments, for the error message

// A profile curve is a list of "edge records" (each a flat list of doubles),
// the first element a kind tag (mirrors ada.geom curve segments):
//   line   = [0, x1,y1,z1, x2,y2,z2]
//   arc    = [1, sx,sy,sz, mx,my,mz, ex,ey,ez]   (start, mid, end)
//   circle = [2, cx,cy,cz, ax,ay,az, r]          (Axis2Placement + radius)
// Build a single TopoDS_Edge from a self-describing flat edge record. The first
// element is a kind tag; the remaining layout depends on the kind. Mirrors
// adapy's make_edge_from_edge (the 3D curve zoo: line/arc/circle/bspline/
// ellipse, full + parametrically-trimmed). Port target so EdgeLoop/OrientedEdge
// boundaries build on adacpp without pythonocc.
//   0 line            : [0, x1,y1,z1, x2,y2,z2]
//   1 arc (3-point)   : [1, sx,sy,sz, mx,my,mz, ex,ey,ez]
//   2 circle (full)   : [2, cx,cy,cz, ax,ay,az, r]
//   5 circle (trimmed): [5, cx,cy,cz, ax,ay,az, r, t_start, t_end]
//   4 ellipse         : [4, cx,cy,cz, ax,ay,az, rdx,rdy,rdz, semi1, semi2,
//                        trim, sx,sy,sz, ex,ey,ez]   (trim=0 → full; pts ignored)
//   3 bspline         : [3, degree, rational, trim, t_start, t_end, n_poles,
//                        <3*n_poles coords>, n_knots, <knots>, <mults>,
//                        <n_poles weights if rational>]
// A circle/arc radius is a positive magnitude; gp_Circ throws Standard_ConstructionError on
// radius <= 0, which aborts the entire solid build (one bad boundary edge drops the whole
// solid as UnableToCreateSolidOCCGeom). A negative radius is a sign/serialization artifact —
// radius has no sign — so take its magnitude. A near-zero radius is genuinely degenerate (a
// point, not an edge): raise a clean, identifiable error rather than OCCT's opaque one.
static double circle_radius_or_throw(double r) {
    const double a = std::abs(r);
    if (a < 1e-9)
        throw std::runtime_error("edge_from_record: degenerate circle radius (|radius| < 1e-9)");
    return a;
}

TopoDS_Edge edge_from_record(const std::vector<double> &e, const RecordAt &at) {
    const int kind = adacpp::edge_record::check(e, at, adacpp::edge_record::Use::Edge);
    if (kind == 0) {
        return BRepBuilderAPI_MakeEdge(gp_Pnt(e[1], e[2], e[3]), gp_Pnt(e[4], e[5], e[6])).Edge();
    }
    if (kind == 1) {
        GC_MakeArcOfCircle arc(gp_Pnt(e[1], e[2], e[3]), gp_Pnt(e[4], e[5], e[6]), gp_Pnt(e[7], e[8], e[9]));
        return BRepBuilderAPI_MakeEdge(arc.Value()).Edge();
    }
    if (kind == 2) {
        // Full circle. Two layouts (length-detected, back-compatible):
        //   new   [loc(3), axis(3), ref(3), radius, start(3)] (len 14) — ref_direction sets the
        //         angular origin and the start point anchors the closed edge's vertex so a seam
        //         edge connects to it (else the vertex lands on OCC's default x-axis → the
        //         cylinder/torus boundary wire fails to close). Emitted for face-bound edges.
        //   legacy[loc(3), axis(3), radius] (len 8) — full circle, default axes. Still emitted for
        //         closed PROFILE curves (extrude/revolve), where anchoring is irrelevant.
        if (e.size() >= 14) {
            const gp_Ax2 ax(gp_Pnt(e[1], e[2], e[3]), gp_Dir(e[4], e[5], e[6]), gp_Dir(e[7], e[8], e[9]));
            const gp_Pnt p_start(e[11], e[12], e[13]);
            return BRepBuilderAPI_MakeEdge(gp_Circ(ax, circle_radius_or_throw(e[10])), p_start, p_start).Edge();
        }
        const gp_Ax2 ax(gp_Pnt(e[1], e[2], e[3]), gp_Dir(e[4], e[5], e[6]));
        return BRepBuilderAPI_MakeEdge(gp_Circ(ax, circle_radius_or_throw(e[7]))).Edge();
    }
    if (kind == 5) {
        // Trimmed arc. new [loc(3), axis(3), ref(3), radius, t0, t1] (len 13) — ref places the arc
        // endpoints at the right angle so they meet adjacent edges. legacy [loc(3), axis(3),
        // radius, t0, t1] (len 10) — default axes.
        if (e.size() >= 13) {
            const gp_Ax2 ax(gp_Pnt(e[1], e[2], e[3]), gp_Dir(e[4], e[5], e[6]), gp_Dir(e[7], e[8], e[9]));
            return BRepBuilderAPI_MakeEdge(gp_Circ(ax, circle_radius_or_throw(e[10])), e[11], e[12]).Edge();
        }
        const gp_Ax2 ax(gp_Pnt(e[1], e[2], e[3]), gp_Dir(e[4], e[5], e[6]));
        return BRepBuilderAPI_MakeEdge(gp_Circ(ax, circle_radius_or_throw(e[7])), e[8], e[9]).Edge();
    }
    if (kind == 4) {
        const gp_Ax2 ax(gp_Pnt(e[1], e[2], e[3]), gp_Dir(e[4], e[5], e[6]), gp_Dir(e[7], e[8], e[9]));
        const gp_Elips el(ax, e[10], e[11]);
        const bool trim = std::lround(e[12]) != 0;
        if (!trim)
            return BRepBuilderAPI_MakeEdge(el).Edge();
        return BRepBuilderAPI_MakeEdge(el, gp_Pnt(e[13], e[14], e[15]), gp_Pnt(e[16], e[17], e[18])).Edge();
    }
    if (kind == 3) {
        const int degree = static_cast<int>(std::lround(e[1]));
        const bool rational = std::lround(e[2]) != 0;
        const bool trim = std::lround(e[3]) != 0;
        const double t_start = e[4], t_end = e[5];
        const gp_Pnt p_start(e[6], e[7], e[8]), p_end(e[9], e[10], e[11]);
        std::size_t i = 12;
        const int n_poles = static_cast<int>(std::lround(e[i++]));
        TColgp_Array1OfPnt poles(1, n_poles);
        for (int p = 1; p <= n_poles; ++p) {
            poles.SetValue(p, gp_Pnt(e[i], e[i + 1], e[i + 2]));
            i += 3;
        }
        const int n_knots = static_cast<int>(std::lround(e[i++]));
        TColStd_Array1OfReal knots(1, n_knots);
        for (int k = 1; k <= n_knots; ++k)
            knots.SetValue(k, e[i++]);
        TColStd_Array1OfInteger mults(1, n_knots);
        for (int k = 1; k <= n_knots; ++k)
            mults.SetValue(k, static_cast<int>(std::lround(e[i++])));
        Handle(Geom_BSplineCurve) curve;
        if (rational) {
            TColStd_Array1OfReal weights(1, n_poles);
            for (int p = 1; p <= n_poles; ++p)
                weights.SetValue(p, e[i++]);
            curve = new Geom_BSplineCurve(poles, weights, knots, mults, degree, Standard_False);
        } else {
            curve = new Geom_BSplineCurve(poles, knots, mults, degree, Standard_False);
        }
        if (trim)
            return BRepBuilderAPI_MakeEdge(curve, t_start, t_end).Edge();
        // No parametric trim: the record's start/end points define the segment of an
        // otherwise-full b-spline curve. Trim by points (OCC projects them onto the curve) —
        // without this the whole curve is used and the edge overshoots the real boundary.
        if (p_start.Distance(p_end) > 1e-9)
            return BRepBuilderAPI_MakeEdge(curve, p_start, p_end).Edge();
        return BRepBuilderAPI_MakeEdge(curve).Edge();
    }
    throw std::runtime_error("edge_from_record: unknown edge kind " + std::to_string(kind));
}

// Build a Geom_Curve (not an edge) from a curve record — used as the generatrix /
// swept curve of a surface of revolution / linear extrusion. Returns the FULL curve
// (the face bounds, not the curve, trim the surface). Handles the curve kinds a
// generatrix realistically takes: B-spline (kind 3, the STEP case), line (kind 0,
// returned as a finite trimmed segment) and full circle (kind 2).
Handle(Geom_Curve) geom_curve_from_record(const std::vector<double> &e, const RecordAt &at) {
    const int kind = adacpp::edge_record::check(e, at, adacpp::edge_record::Use::Generatrix);
    if (kind == 0) {
        const gp_Pnt a(e[1], e[2], e[3]), b(e[4], e[5], e[6]);
        Handle(Geom_Line) ln = new Geom_Line(a, gp_Dir(gp_Vec(a, b)));
        return new Geom_TrimmedCurve(ln, 0.0, a.Distance(b));
    }
    if (kind == 2) {
        const gp_Ax2 ax(gp_Pnt(e[1], e[2], e[3]), gp_Dir(e[4], e[5], e[6]));
        return new Geom_Circle(ax, circle_radius_or_throw(e[7]));
    }
    if (kind == 3) {
        const int degree = static_cast<int>(std::lround(e[1]));
        const bool rational = std::lround(e[2]) != 0;
        std::size_t i = 12; // skip kind,degree,rational,trim,t0,t1,pstart(3),pend(3)
        const int n_poles = static_cast<int>(std::lround(e[i++]));
        TColgp_Array1OfPnt poles(1, n_poles);
        for (int p = 1; p <= n_poles; ++p) {
            poles.SetValue(p, gp_Pnt(e[i], e[i + 1], e[i + 2]));
            i += 3;
        }
        const int n_knots = static_cast<int>(std::lround(e[i++]));
        TColStd_Array1OfReal knots(1, n_knots);
        for (int k = 1; k <= n_knots; ++k)
            knots.SetValue(k, e[i++]);
        TColStd_Array1OfInteger mults(1, n_knots);
        for (int k = 1; k <= n_knots; ++k)
            mults.SetValue(k, static_cast<int>(std::lround(e[i++])));
        if (rational) {
            TColStd_Array1OfReal weights(1, n_poles);
            for (int p = 1; p <= n_poles; ++p)
                weights.SetValue(p, e[i++]);
            return new Geom_BSplineCurve(poles, weights, knots, mults, degree, Standard_False);
        }
        return new Geom_BSplineCurve(poles, knots, mults, degree, Standard_False);
    }
    throw std::runtime_error("geom_curve_from_record: unsupported generatrix kind " + std::to_string(kind));
}

// `arg` (and `bound`, for a list of curves) names the edges in an error message.
TopoDS_Wire wire_from_edges(const std::vector<std::vector<double>> &edges, const char *arg, long bound = -1) {
    BRepBuilderAPI_MakeWire wm;
    for (std::size_t i = 0; i < edges.size(); ++i) {
        wm.Add(edge_from_record(edges[i], {arg, bound, static_cast<long>(i)}));
    }
    wm.Build();
    return wm.Wire();
}

TopoDS_Shape face_from_edges(const std::vector<std::vector<double>> &edges, const char *arg, long bound = -1) {
    return BRepBuilderAPI_MakeFace(wire_from_edges(edges, arg, bound)).Shape();
}

// Build a wire (open or closed) from a list of edge records. Backs adapy's
// make_wire_from_edge_loop for the active backend.
ShapeHandle build_wire_impl(const std::vector<std::vector<double>> &edges) {
    return ShapeHandle(wire_from_edges(edges, "edges"));
}

// Wire-filled face (WireFilledFace): interpolate a smooth surface through the
// boundary edges with BRepOffsetAPI_MakeFilling. Port of adapy's
// make_face_from_wire_filled (the SAT exppc-unrecoverable-surface fallback).
ShapeHandle build_filled_face_impl(const std::vector<std::vector<double>> &edges) {
    if (edges.size() < 3)
        throw std::runtime_error("build_filled_face: need >= 3 boundary edges");
    BRepOffsetAPI_MakeFilling filler;
    for (std::size_t i = 0; i < edges.size(); ++i)
        filler.Add(edge_from_record(edges[i], {"edges", -1, static_cast<long>(i)}), GeomAbs_C0);
    filler.Build();
    if (!filler.IsDone())
        throw std::runtime_error("build_filled_face: MakeFilling failed");
    return ShapeHandle(filler.Shape());
}

// Place a shape built in the XY frame at an Axis2Placement3D — the gp_Ax3
// change-of-basis + translation (= adapy's transform_shape_to_pos).
TopoDS_Shape place_at(TopoDS_Shape shape, const std::array<double, 3> &loc, const std::array<double, 3> &axis,
                      const std::array<double, 3> &ref_dir) {
    gp_Trsf rot;
    const gp_Ax3 ax_global(gp_Pnt(0, 0, 0), gp_Dir(0, 0, 1), gp_Dir(1, 0, 0));
    const gp_Ax3 ax_local(gp_Pnt(0, 0, 0), gp_Dir(axis[0], axis[1], axis[2]),
                          gp_Dir(ref_dir[0], ref_dir[1], ref_dir[2]));
    rot.SetTransformation(ax_local, ax_global);
    shape = BRepBuilderAPI_Transform(shape, rot, true).Shape();
    gp_Trsf tr;
    tr.SetTranslation(gp_Vec(loc[0], loc[1], loc[2]));
    return BRepBuilderAPI_Transform(shape, tr, true).Shape();
}

// Face-based surface model: a set of polygon faces fused into one shell.
// Port of adapy's make_shell_from_face_based_surface_geom. Each polygon is a
// closed loop of 3D points.
// Single planar face from a closed polygon of points (auto-closed). Ports adapy
// OccBackend.polygon_face — used to feed internal divider faces into
// make_volumes_from_faces so a lofted solid partitions into one cell per band.
ShapeHandle polygon_face_impl(const std::vector<std::array<double, 3>> &poly) {
    if (poly.size() < 3)
        throw std::runtime_error("polygon_face: need at least 3 points");
    BRepBuilderAPI_MakePolygon mp;
    for (const auto &p : poly)
        mp.Add(gp_Pnt(p[0], p[1], p[2]));
    mp.Close();
    return ShapeHandle(BRepBuilderAPI_MakeFace(mp.Wire(), Standard_True).Face());
}

ShapeHandle build_face_based_surface_model_impl(const std::vector<std::vector<std::array<double, 3>>> &polygons) {
    TopoDS_Shape result;
    bool first = true;
    for (const auto &poly : polygons) {
        if (poly.size() < 3)
            continue;
        BRepBuilderAPI_MakeWire wm;
        for (std::size_t i = 0; i < poly.size(); ++i) {
            const auto &a = poly[i];
            const auto &b = poly[(i + 1) % poly.size()];
            wm.Add(BRepBuilderAPI_MakeEdge(gp_Pnt(a[0], a[1], a[2]), gp_Pnt(b[0], b[1], b[2])).Edge());
        }
        wm.Build();
        const TopoDS_Shape face = BRepBuilderAPI_MakeFace(wm.Wire()).Shape();
        if (first) {
            result = face;
            first = false;
        } else {
            result = BRepAlgoAPI_Fuse(face, result).Shape();
        }
    }
    if (first) {
        throw std::runtime_error("build_face_based_surface_model: no faces");
    }
    return ShapeHandle(result);
}

// Curve-bounded planar face (shell representation of plates/beams): outer
// profile face minus inner voids, placed. Port of adapy's
// make_shell_from_curve_bounded_plane_geom.
ShapeHandle build_planar_face_impl(const std::vector<std::vector<double>> &outer,
                                   const std::vector<std::vector<std::vector<double>>> &inners,
                                   std::array<double, 3> loc, std::array<double, 3> axis,
                                   std::array<double, 3> ref_dir) {
    TopoDS_Shape face = face_from_edges(outer, "outer");
    for (std::size_t i = 0; i < inners.size(); ++i) {
        face = BRepAlgoAPI_Cut(face, face_from_edges(inners[i], "inners", static_cast<long>(i))).Shape();
    }
    return ShapeHandle(place_at(face, loc, axis, ref_dir));
}

// Build a trimmed face over a B-spline surface (with knots; rational if weights
// supplied). Port of adapy's make_bspline_surface_with_knots + a natural-UV
// MakeFace — the common PlateCurved / loft-derived case where the surface's knot
// range already spans the plate, so no explicit boundary trimming is needed.
// control_points is row-major [num_u][num_v]; weights empty => non-rational.
// Construct a Geom_BSplineSurface from the adapy BSplineSurfaceWithKnots data
// (rational when weights non-empty). Shared by the natural-UV face builder and
// the bounds-trimmed AdvancedFace builder.
Handle(Geom_BSplineSurface) make_bspline_surface(int u_degree, int v_degree,
                                                 const std::vector<std::vector<std::array<double, 3>>> &control_points,
                                                 const std::vector<double> &u_knots, const std::vector<double> &v_knots,
                                                 const std::vector<int> &u_mults, const std::vector<int> &v_mults,
                                                 const std::vector<std::vector<double>> &weights) {
    const int num_u = static_cast<int>(control_points.size());
    if (num_u == 0)
        throw std::runtime_error("make_bspline_surface: empty control point grid");
    const int num_v = static_cast<int>(control_points[0].size());
    adacpp::edge_record::check_grid("control_points", control_points, num_u, num_v);
    if (!weights.empty())
        adacpp::edge_record::check_grid("weights", weights, num_u, num_v);
    adacpp::edge_record::check_finite("u_knots", u_knots);
    adacpp::edge_record::check_finite("v_knots", v_knots);

    TColgp_Array2OfPnt poles(1, num_u, 1, num_v);
    // A row's sum is finite only when its values are: one look at each value would cost measurable time on a large
    // grid.
    for (int u = 0; u < num_u; ++u) {
        double sum = 0.0;
        for (int v = 0; v < num_v; ++v) {
            const auto &p = control_points[u][v];
            poles.SetValue(u + 1, v + 1, gp_Pnt(p[0], p[1], p[2]));
            sum += p[0] + p[1] + p[2];
        }
        if (!std::isfinite(sum))
            adacpp::edge_record::check_finite("control_points[" + std::to_string(u) + "]", control_points[u]);
    }
    TColStd_Array1OfReal knots_u(1, static_cast<int>(u_knots.size()));
    for (std::size_t i = 0; i < u_knots.size(); ++i)
        knots_u.SetValue(static_cast<int>(i) + 1, u_knots[i]);
    TColStd_Array1OfReal knots_v(1, static_cast<int>(v_knots.size()));
    for (std::size_t i = 0; i < v_knots.size(); ++i)
        knots_v.SetValue(static_cast<int>(i) + 1, v_knots[i]);
    TColStd_Array1OfInteger mults_u(1, static_cast<int>(u_mults.size()));
    for (std::size_t i = 0; i < u_mults.size(); ++i)
        mults_u.SetValue(static_cast<int>(i) + 1, u_mults[i]);
    TColStd_Array1OfInteger mults_v(1, static_cast<int>(v_mults.size()));
    for (std::size_t i = 0; i < v_mults.size(); ++i)
        mults_v.SetValue(static_cast<int>(i) + 1, v_mults[i]);

    if (!weights.empty()) {
        TColStd_Array2OfReal w(1, num_u, 1, num_v);
        for (int u = 0; u < num_u; ++u) {
            double sum = 0.0;
            for (int v = 0; v < num_v; ++v) {
                w.SetValue(u + 1, v + 1, weights[u][v]);
                sum += weights[u][v];
            }
            if (!std::isfinite(sum))
                adacpp::edge_record::check_finite("weights[" + std::to_string(u) + "]", weights[u]);
        }
        return new Geom_BSplineSurface(poles, w, knots_u, knots_v, mults_u, mults_v, u_degree, v_degree, Standard_False,
                                       Standard_False);
    }
    return new Geom_BSplineSurface(poles, knots_u, knots_v, mults_u, mults_v, u_degree, v_degree, Standard_False,
                                   Standard_False);
}

// Build a face edge from a 2D pcurve record (kind 6) laid on `surf`:
//   [6, degree, rational, closed, n_poles, <2*n_poles uv>, n_knots, <knots>,
//    <mults>, <n_poles weights if rational>,
//    <optional tail: 1, t0, t1  |  2, t0, t1, sx, sy, sz, ex, ey, ez>]
// The 3D parametrization is derived by OCCT from surface(pcurve(t)), so 2D/3D
// stay consistent — the SAT-pcurve path adapy's make_face_from_geom prefers.
// The optional tail is the owning edge's trim. SAT pcurves typically span the
// FULL underlying curve, so without a trim the edge overshoots its segment and
// the boundary wire fails to connect. Preferred trim (flag 2): the edge's
// declared 3D vertices, projected point -> surface UV -> pcurve param — exact
// regardless of parameterization. Fallback (flag 1 or failed projection): the
// edge's curve-params, tried directly and negated (per the ACIS SAT spec a
// reversed-sense edge stores its params as (-b, -a) of the true range [a, b]);
// note an ACIS bs2 pcurve is a fit approximation with its own parameterization,
// so curve-params can land slightly off (cm-scale) — hence the projection path.
TopoDS_Edge edge_from_pcurve(const std::vector<double> &e, const Handle(Geom_Surface) & surf, const RecordAt &at) {
    adacpp::edge_record::check(e, at, adacpp::edge_record::Use::Pcurve);
    const int degree = static_cast<int>(std::lround(e[1]));
    const bool rational = std::lround(e[2]) != 0;
    const bool closed = std::lround(e[3]) != 0;
    std::size_t i = 4;
    const int n = static_cast<int>(std::lround(e[i++]));
    TColgp_Array1OfPnt2d poles(1, n);
    for (int p = 1; p <= n; ++p) {
        poles.SetValue(p, gp_Pnt2d(e[i], e[i + 1]));
        i += 2;
    }
    const int nk = static_cast<int>(std::lround(e[i++]));
    TColStd_Array1OfReal knots(1, nk);
    for (int k = 1; k <= nk; ++k)
        knots.SetValue(k, e[i++]);
    TColStd_Array1OfInteger mults(1, nk);
    for (int k = 1; k <= nk; ++k)
        mults.SetValue(k, static_cast<int>(std::lround(e[i++])));
    Handle(Geom2d_BSplineCurve) c2d;
    if (rational) {
        TColStd_Array1OfReal w(1, n);
        for (int p = 1; p <= n; ++p)
            w.SetValue(p, e[i++]);
        c2d = new Geom2d_BSplineCurve(poles, w, knots, mults, degree, closed);
    } else {
        c2d = new Geom2d_BSplineCurve(poles, knots, mults, degree, closed);
    }
    const double cf = c2d->FirstParameter(), cl = c2d->LastParameter();
    double lo = cf, hi = cl;
    bool trimmed = false;
    const std::size_t tail = e.size() - i;
    const int flag = tail >= 3 ? static_cast<int>(std::lround(e[i])) : 0;

    if (flag == 2 && tail >= 9) {
        // Geometric trim: declared 3D vertex -> surface UV -> pcurve param.
        const gp_Pnt ps(e[i + 3], e[i + 4], e[i + 5]), pe(e[i + 6], e[i + 7], e[i + 8]);
        try {
            GeomAPI_ProjectPointOnSurf prj_s(ps, surf), prj_e(pe, surf);
            if (prj_s.NbPoints() > 0 && prj_e.NbPoints() > 0) {
                Standard_Real us, vs, ue, ve;
                prj_s.LowerDistanceParameters(us, vs);
                prj_e.LowerDistanceParameters(ue, ve);
                Geom2dAPI_ProjectPointOnCurve p2s(gp_Pnt2d(us, vs), c2d), p2e(gp_Pnt2d(ue, ve), c2d);
                if (p2s.NbPoints() > 0 && p2e.NbPoints() > 0) {
                    const double ta = p2s.LowerDistanceParameter(), tb = p2e.LowerDistanceParameter();
                    lo = std::max(std::min(ta, tb), cf);
                    hi = std::min(std::max(ta, tb), cl);
                    trimmed = hi - lo > 1e-12;
                }
            }
        } catch (const Standard_Failure &) {
            // projection failed — fall through to the param-range trim below
        }
    }
    if (!trimmed && flag >= 1) {
        const double t0 = e[i + 1], t1 = e[i + 2];
        const double a = std::min(t0, t1), b = std::max(t0, t1);
        const double tolp = 1e-9 + 1e-6 * (cl - cf);
        if (a >= cf - tolp && b <= cl + tolp) {
            lo = std::max(a, cf);
            hi = std::min(b, cl);
        } else if (-b >= cf - tolp && -a <= cl + tolp) { // ACIS reversed-sense edge: params negated
            lo = std::max(-b, cf);
            hi = std::min(-a, cl);
        } else {
            lo = cf; // trim doesn't map into this pcurve's range — keep the full range
            hi = cl;
        }
    }
    return BRepBuilderAPI_MakeEdge(c2d, surf, lo, hi).Edge();
}

ShapeHandle build_bspline_surface_face_impl(int u_degree, int v_degree,
                                            const std::vector<std::vector<std::array<double, 3>>> &control_points,
                                            const std::vector<double> &u_knots, const std::vector<double> &v_knots,
                                            const std::vector<int> &u_mults, const std::vector<int> &v_mults,
                                            const std::vector<std::vector<double>> &weights, double tol) {
    Handle(Geom_BSplineSurface) surf =
        make_bspline_surface(u_degree, v_degree, control_points, u_knots, v_knots, u_mults, v_mults, weights);
    return ShapeHandle(BRepBuilderAPI_MakeFace(surf, tol).Face());
}

// Full bounds-trimmed AdvancedFace over a B-spline surface. Port of adapy's
// make_face_from_geom (SAT-pcurve path): build each boundary wire from its
// edges — a kind-6 record builds the edge from its 2D pcurve laid on the
// surface (3D derived as surface(pcurve(t))), any other kind builds a 3D edge —
// trim the surface to the outer wire, add inner wires as holes, then materialise
// 3D curves (BRepLib::BuildCurves3d). bounds[0] is the outer boundary.
ShapeHandle build_advanced_face_bspline_impl(int u_degree, int v_degree,
                                             const std::vector<std::vector<std::array<double, 3>>> &control_points,
                                             const std::vector<double> &u_knots, const std::vector<double> &v_knots,
                                             const std::vector<int> &u_mults, const std::vector<int> &v_mults,
                                             const std::vector<std::vector<double>> &weights,
                                             const std::vector<std::vector<std::vector<double>>> &bounds) {
    if (bounds.empty())
        throw std::runtime_error("build_advanced_face: no bounds");
    Handle(Geom_BSplineSurface) surf =
        make_bspline_surface(u_degree, v_degree, control_points, u_knots, v_knots, u_mults, v_mults, weights);

    bool has_3d_edge = false;
    auto wire_of = [&](std::size_t bound) -> TopoDS_Wire {
        BRepBuilderAPI_MakeWire wm;
        for (std::size_t i = 0; i < bounds[bound].size(); ++i) {
            const std::vector<double> &rec = bounds[bound][i];
            const RecordAt at{"bounds", static_cast<long>(bound), static_cast<long>(i)};
            if (adacpp::edge_record::is_pcurve(rec)) {
                wm.Add(edge_from_pcurve(rec, surf, at));
            } else {
                wm.Add(edge_from_record(rec, at));
                has_3d_edge = true;
            }
        }
        wm.Build();
        if (!wm.IsDone())
            throw std::runtime_error("build_advanced_face: wire build failed");
        return wm.Wire();
    };

    BRepBuilderAPI_MakeFace fm(surf, wire_of(0));
    for (std::size_t b = 1; b < bounds.size(); ++b)
        fm.Add(wire_of(b));
    if (!fm.IsDone())
        throw std::runtime_error("build_advanced_face: MakeFace failed");
    TopoDS_Face face = fm.Face();
    BRepLib::BuildCurves3d(face); // pcurve-built edges have no 3D curve yet
    if (has_3d_edge) {
        // A boundary given as 3D curves only (no 2D pcurve on the surface) leaves the face without
        // the pcurves every downstream algorithm reads: BRepCheck calls it invalid, BRepMesh grids
        // nothing, and BRepBuilderAPI_Sewing drops it -- a thickened curved shell's B-spline side
        // walls (ruled strips between the two offset faces) then vanished from the sewn shell and
        // only an end face survived. ShapeFix_Face projects each such edge onto the surface
        // (ShapeFix_Edge::FixAddPCurve) and SameParameter reconciles 3D/2D, as the analytic-surface
        // builder already does.
        ShapeFix_Face fixer(face);
        fixer.Perform();
        face = fixer.Face();
        try {
            BRepLib::SameParameter(face, 1.0e-6, Standard_True);
        } catch (const Standard_Failure &) {
            // keep the ShapeFix'd face; BRepMesh rebuilds what it needs
        }
    }
    // A loop running clockwise in the surface's own (u, v) bounds the face from outside: BRepCheck
    // reports BadOrientationOfSubshape and the face measures a negative area. That is how a face
    // whose sense is opposite to its surface's normal arrives (an AdvancedFace with
    // same_sense=false: its loops are counter-clockwise about the FACE normal), and this builder is
    // not told the sense. Turn the loops round and the face with them, so the region is the one the
    // loops bound and the face keeps the side they imply.
    {
        GProp_GProps props;
        BRepGProp::SurfaceProperties(face, props);
        if (props.Mass() < 0.0) {
            TopoDS_Face fwd = TopoDS::Face(face.Oriented(TopAbs_FORWARD));
            TopoDS_Face turned = TopoDS::Face(fwd.EmptyCopied());
            BRep_Builder bb;
            for (TopoDS_Iterator it(fwd); it.More(); it.Next())
                bb.Add(turned, it.Value().Reversed());
            turned.Orientation(TopAbs_REVERSED);
            face = turned;
        }
    }
    return ShapeHandle(face);
}

// Bounds-trimmed AdvancedFace over a PLANE surface (flat SAT/IFC plates). The face is built on
// the DECLARED plane (loc + axis normal): an only-near-planar boundary wire (import tolerance
// above Precision::Confusion) still trims it, whereas MakeFace(wire) alone runs FindPlane and
// fails ("MakeFace failed") on such wires. Falls back to inferring the plane from the wire when
// the declared normal is degenerate. bounds[0] is the outer boundary, the rest are holes.
ShapeHandle build_advanced_face_planar_impl(std::array<double, 3> loc, std::array<double, 3> axis,
                                            std::array<double, 3> /*ref_dir*/,
                                            const std::vector<std::vector<std::vector<double>>> &bounds) {
    if (bounds.empty())
        throw std::runtime_error("build_advanced_face_planar: no bounds");

    auto wire_of = [&](std::size_t bound) -> TopoDS_Wire {
        BRepBuilderAPI_MakeWire wm;
        for (std::size_t i = 0; i < bounds[bound].size(); ++i)
            wm.Add(edge_from_record(bounds[bound][i], {"bounds", static_cast<long>(bound), static_cast<long>(i)}));
        wm.Build();
        if (!wm.IsDone())
            throw std::runtime_error("build_advanced_face_planar: wire build failed");
        return wm.Wire();
    };

    const bool have_axis = (std::abs(axis[0]) + std::abs(axis[1]) + std::abs(axis[2])) > 1e-9;

    TopoDS_Face face;
    bool done = false;

    // Build on the EXPLICIT declared plane (loc + axis normal), projecting each wire onto it. This is
    // exception-guarded, unlike the FindPlane path below whose hole-Add can hard-CRASH (SIGSEGV, not a
    // catchable Standard_Failure) when a holed face's plane is diagonally oriented. Factored into a
    // lambda so it can run either FIRST (for holed faces, to sidestep that crash) or as the
    // near-planar fallback for a single-boundary face.
    auto try_declared_plane = [&]() {
        if (done || !have_axis)
            return;
        try {
            const gp_Pln pln(gp_Pnt(loc[0], loc[1], loc[2]), gp_Dir(axis[0], axis[1], axis[2]));
            BRepBuilderAPI_MakeFace fm(pln, wire_of(0), Standard_True);
            for (std::size_t b = 1; b < bounds.size(); ++b)
                fm.Add(wire_of(b));
            if (fm.IsDone()) {
                face = fm.Face();
                done = true;
            }
        } catch (const Standard_Failure &) {
            // degenerate declared normal / projection failure → reported below
        }
    };

    // A holed face (bounds.size() > 1) with a valid declared plane builds on that explicit plane
    // FIRST. The FindPlane primary path below adds each hole wire with an unguarded MakeFace::Add,
    // which SIGSEGVs on faces whose plane is diagonally oriented — an uncatchable crash, so the
    // guarded fallback would never be reached if we hit it. For a single-boundary face we keep
    // FindPlane primary: it also builds each edge's 2D p-curve, so a curved-boundary flat plate meshes.
    if (have_axis && bounds.size() > 1)
        try_declared_plane();

    // Primary (single boundary, or no declared axis): infer the plane from the wire — this also builds
    // each edge's 2D p-curve (incl. a B-spline boundary edge), so a curved-boundary flat plate meshes.
    if (!done) {
        BRepBuilderAPI_MakeFace fm(wire_of(0), Standard_True);
        for (std::size_t b = 1; b < bounds.size(); ++b)
            fm.Add(wire_of(b));
        if (fm.IsDone()) {
            face = fm.Face();
            done = true;
        }
    }
    // Fallback: a only-near-planar wire (import tolerance above Precision::Confusion) defeats FindPlane
    // above — build on the DECLARED plane instead (no-op if the explicit build already ran).
    try_declared_plane();

    if (!done)
        throw std::runtime_error("build_advanced_face_planar: MakeFace failed");
    ShapeFix_Face fixer(face);
    fixer.Perform();
    return ShapeHandle(fixer.Face());
}

// Bounds-trimmed AdvancedFace over an explicitly-positioned analytic surface
// (cylinder / cone / torus). Unlike the planar path the surface is NOT inferred
// from the wire; the boundary wire trims the given surface. The 3D boundary edges
// (LINEs + CIRCLE arcs) carry no UV p-curve, so ShapeFix_Face projects them onto
// the surface and SameParameter reconciles 3D/2D so BRepMesh can grid the face.
// Mirrors adapy's make_closed_shell_from_geom analytic AdvancedFace path.
static ShapeHandle bounds_trimmed_analytic_face(const Handle(Geom_Surface) & surf,
                                                const std::vector<std::vector<std::vector<double>>> &bounds,
                                                const char *who) {
    if (bounds.empty())
        throw std::runtime_error(std::string(who) + ": no bounds");

    // A kind-6 record is a 2D pcurve laid on `surf` (3D derived as surface(pcurve(t))) — this is
    // how a boundary whose edges do NOT lie on the surface (a cylinder trimmed by a diagonal
    // joint cut, whose edges are chords/helices) is put ON the surface so BRepMesh tessellates it
    // curved; without pcurves such a face meshed flat/degenerate. Mirrors build_advanced_face_bspline.
    bool has_pcurve = false;
    auto wire_of = [&](std::size_t bound) -> TopoDS_Wire {
        BRepBuilderAPI_MakeWire wm;
        for (std::size_t i = 0; i < bounds[bound].size(); ++i) {
            const std::vector<double> &rec = bounds[bound][i];
            const RecordAt at{"bounds", static_cast<long>(bound), static_cast<long>(i)};
            if (adacpp::edge_record::is_pcurve(rec)) {
                wm.Add(edge_from_pcurve(rec, surf, at));
                has_pcurve = true;
            } else {
                wm.Add(edge_from_record(rec, at));
            }
        }
        wm.Build();
        if (!wm.IsDone())
            throw std::runtime_error(std::string(who) + ": wire build failed");
        return wm.Wire();
    };

    BRepBuilderAPI_MakeFace fm(surf, wire_of(0), Standard_True);
    for (std::size_t b = 1; b < bounds.size(); ++b)
        fm.Add(wire_of(b));
    if (!fm.IsDone())
        throw std::runtime_error(std::string(who) + ": MakeFace failed");
    TopoDS_Face face = fm.Face();

    // pcurve-built edges carry no 3D curve yet — materialise them from surface(pcurve(t)) so
    // sewing/tessellation have real 3D geometry (mirrors the B-spline face path).
    if (has_pcurve)
        BRepLib::BuildCurves3d(face);

    ShapeFix_Face fixer(face);
    fixer.Perform();
    face = fixer.Face();
    // SameParameter is best-effort: an unbounded surface (e.g. Geom_SurfaceOfLinearExtrusion,
    // infinite in V) can make it throw StdFail_NotDone while reconciling pcurves. A face that
    // fails it is still a valid B-rep — BRepMesh rebuilds pcurves on demand — so don't let one
    // step sink the whole face.
    try {
        BRepLib::SameParameter(face, 1.0e-6, Standard_True);
    } catch (const Standard_Failure &) {
        // keep the ShapeFix'd face as-is
    }
    return ShapeHandle(face);
}

static gp_Ax3 _ax3(const std::array<double, 3> &loc, const std::array<double, 3> &axis,
                   const std::array<double, 3> &ref_dir) {
    return gp_Ax3(gp_Pnt(loc[0], loc[1], loc[2]), gp_Dir(axis[0], axis[1], axis[2]),
                  gp_Dir(ref_dir[0], ref_dir[1], ref_dir[2]));
}

ShapeHandle build_advanced_face_cylindrical_impl(std::array<double, 3> loc, std::array<double, 3> axis,
                                                 std::array<double, 3> ref_dir, double radius,
                                                 const std::vector<std::vector<std::vector<double>>> &bounds) {
    Handle(Geom_CylindricalSurface) surf = new Geom_CylindricalSurface(_ax3(loc, axis, ref_dir), radius);
    return bounds_trimmed_analytic_face(surf, bounds, "build_advanced_face_cylindrical");
}

ShapeHandle build_advanced_face_conical_impl(std::array<double, 3> loc, std::array<double, 3> axis,
                                             std::array<double, 3> ref_dir, double radius, double semi_angle,
                                             const std::vector<std::vector<std::vector<double>>> &bounds) {
    // Geom_ConicalSurface(ax3, semi_angle, ref_radius)
    Handle(Geom_ConicalSurface) surf = new Geom_ConicalSurface(_ax3(loc, axis, ref_dir), semi_angle, radius);
    return bounds_trimmed_analytic_face(surf, bounds, "build_advanced_face_conical");
}

ShapeHandle build_advanced_face_toroidal_impl(std::array<double, 3> loc, std::array<double, 3> axis,
                                              std::array<double, 3> ref_dir, double major_radius, double minor_radius,
                                              const std::vector<std::vector<std::vector<double>>> &bounds) {
    Handle(Geom_ToroidalSurface) surf = new Geom_ToroidalSurface(_ax3(loc, axis, ref_dir), major_radius, minor_radius);
    return bounds_trimmed_analytic_face(surf, bounds, "build_advanced_face_toroidal");
}

// Bounds-trimmed AdvancedFace over a surface of revolution: revolve the generatrix
// curve (the meridian — a B-spline / line / circle, passed as a curve record) about
// the axis, then trim the resulting surface to the boundary wire(s). Mirrors the
// analytic builders; libtess2 covers this OCC-free (SURF_REVOLUTION), this is the
// OCC AdacppBackend.build path for full-B-rep export (ifc/step).
ShapeHandle
build_advanced_face_surface_of_revolution_impl(std::array<double, 3> axis_loc, std::array<double, 3> axis_dir,
                                               const std::vector<double> &generatrix,
                                               const std::vector<std::vector<std::vector<double>>> &bounds) {
    try {
        Handle(Geom_Curve) gen = geom_curve_from_record(generatrix, {"generatrix"});
        Handle(Geom_SurfaceOfRevolution) surf = new Geom_SurfaceOfRevolution(
            gen, gp_Ax1(gp_Pnt(axis_loc[0], axis_loc[1], axis_loc[2]), gp_Dir(axis_dir[0], axis_dir[1], axis_dir[2])));
        return bounds_trimmed_analytic_face(surf, bounds, "build_advanced_face_surface_of_revolution");
    } catch (const Standard_Failure &ex) {
        throw std::runtime_error(std::string("build_advanced_face_surface_of_revolution: ") + ex.GetMessageString());
    }
}

// Bounds-trimmed AdvancedFace over a surface of linear extrusion: extrude the swept
// curve along `direction`, then trim to the boundary wire(s). (libtess2 covers this
// OCC-free via SURF_LIN_EXTRUSION; OCC path for B-rep export.)
ShapeHandle
build_advanced_face_surface_of_linear_extrusion_impl(std::array<double, 3> direction, const std::vector<double> &swept,
                                                     const std::vector<std::vector<std::vector<double>>> &bounds) {
    // Wrap in a catch so an OCC SameParameter/MakeFace failure on the extrusion face
    // surfaces as a clean error (callers fall back / libtess2 covers it OCC-free)
    // instead of propagating a raw OCCT abort.
    // NOTE: OCC face construction over a B-spline-generatrix linear-extrusion surface currently
    // fails (BRepBuilderAPI_MakeFace can't project the 3D boundary wire onto the infinite-V
    // surface; SameParameter / explicit p-curve projection were also tried). Caught + reported
    // cleanly; libtess2 (SURF_LIN_EXTRUSION, OCC-free) is the working path for this surface today.
    try {
        Handle(Geom_Curve) gen = geom_curve_from_record(swept, {"swept"});
        Handle(Geom_SurfaceOfLinearExtrusion) surf =
            new Geom_SurfaceOfLinearExtrusion(gen, gp_Dir(direction[0], direction[1], direction[2]));
        return bounds_trimmed_analytic_face(surf, bounds, "build_advanced_face_surface_of_linear_extrusion");
    } catch (const Standard_Failure &ex) {
        throw std::runtime_error(std::string("build_advanced_face_surface_of_linear_extrusion: ") +
                                 ex.GetMessageString());
    }
}

// Extract the 2D UV pcurve of an edge on a face (BRep_Tool::CurveOnSurface →
// trim → Geom2dConvert::CurveToBSplineCurve), plus the edge's 3D endpoints.
// Port of adapy's _extract_pcurve + _edge_endpoints. has_pcurve=false when OCC
// reports no curve-on-surface or the BSpline conversion fails.
PcurveData extract_pcurve(const TopoDS_Edge &edge, const TopoDS_Face &face) {
    PcurveData pc;
    const gp_Pnt pf = BRep_Tool::Pnt(TopExp::FirstVertex(edge, Standard_True));
    const gp_Pnt pl = BRep_Tool::Pnt(TopExp::LastVertex(edge, Standard_True));
    pc.start = {pf.X(), pf.Y(), pf.Z()};
    pc.end = {pl.X(), pl.Y(), pl.Z()};

    Standard_Real f = 0.0, l = 0.0;
    Handle(Geom2d_Curve) c2d = BRep_Tool::CurveOnSurface(edge, face, f, l);
    if (c2d.IsNull())
        return pc;
    Handle(Geom2d_Curve) trimmed = (l > f) ? Handle(Geom2d_Curve)(new Geom2d_TrimmedCurve(c2d, f, l)) : c2d;
    Handle(Geom2d_BSplineCurve) bsp;
    try {
        bsp = Geom2dConvert::CurveToBSplineCurve(trimmed);
    } catch (const Standard_Failure &) {
        return pc;
    }
    if (bsp.IsNull())
        return pc;

    pc.degree = bsp->Degree();
    for (int i = 1; i <= bsp->NbPoles(); ++i) {
        const gp_Pnt2d p = bsp->Pole(i);
        pc.control_points.push_back({p.X(), p.Y()});
    }
    for (int i = 1; i <= bsp->NbKnots(); ++i) {
        pc.knots.push_back(bsp->Knot(i));
        pc.multiplicities.push_back(bsp->Multiplicity(i));
    }
    if (bsp->IsRational()) {
        for (int i = 1; i <= bsp->NbPoles(); ++i)
            pc.weights.push_back(bsp->Weight(i));
    }
    pc.closed = bsp->IsClosed();
    pc.has_pcurve = true;
    return pc;
}

// Decompose a B-spline face into surface params + per-wire ordered edge pcurves.
// Reverse of build_advanced_face_bspline; port of adapy's occ_face_to_ada_face
// (+ get_bsplinesurface_with_knots / get_wires_from_face). Lets the SAT/STEP
// face→AdvancedFace round-trip run on adacpp with no pythonocc.
AdvancedFaceData face_to_advanced_face_impl(const ShapeHandle &sh) {
    const TopoDS_Shape &s = require_shape(sh.topods(), "face_to_advanced_face");
    TopoDS_Face face;
    if (s.ShapeType() == TopAbs_FACE) {
        face = TopoDS::Face(s);
    } else {
        TopExp_Explorer exp(s, TopAbs_FACE);
        if (!exp.More())
            throw std::runtime_error("face_to_advanced_face: shape has no face");
        face = TopoDS::Face(exp.Current());
    }
    Handle(Geom_BSplineSurface) bs = Handle(Geom_BSplineSurface)::DownCast(BRep_Tool::Surface(face));
    if (bs.IsNull())
        throw std::runtime_error("face_to_advanced_face: face surface is not a B-spline");

    AdvancedFaceData out;
    out.u_degree = bs->UDegree();
    out.v_degree = bs->VDegree();
    const int nu = bs->NbUPoles(), nv = bs->NbVPoles();
    out.poles.assign(nu, std::vector<std::array<double, 3>>(nv));
    const bool rational = bs->IsURational() || bs->IsVRational();
    if (rational)
        out.weights.assign(nu, std::vector<double>(nv, 1.0));
    for (int u = 1; u <= nu; ++u) {
        for (int v = 1; v <= nv; ++v) {
            const gp_Pnt p = bs->Pole(u, v);
            out.poles[u - 1][v - 1] = {p.X(), p.Y(), p.Z()};
            if (rational)
                out.weights[u - 1][v - 1] = bs->Weight(u, v);
        }
    }
    for (int i = 1; i <= bs->NbUKnots(); ++i) {
        out.u_knots.push_back(bs->UKnot(i));
        out.u_multiplicities.push_back(bs->UMultiplicity(i));
    }
    for (int i = 1; i <= bs->NbVKnots(); ++i) {
        out.v_knots.push_back(bs->VKnot(i));
        out.v_multiplicities.push_back(bs->VMultiplicity(i));
    }
    out.u_closed = bs->IsUClosed();
    out.v_closed = bs->IsVClosed();

    for (TopExp_Explorer we(face, TopAbs_WIRE); we.More(); we.Next()) {
        const TopoDS_Wire wire = TopoDS::Wire(we.Current());
        std::vector<PcurveData> bound;
        for (BRepTools_WireExplorer ee(wire, face); ee.More(); ee.Next()) {
            bound.push_back(extract_pcurve(ee.Current(), face));
        }
        if (!bound.empty())
            out.bounds.push_back(std::move(bound));
    }
    return out;
}

// Prism-extrude a face by `thickness` along its surface normal at the
// parametric centre. Port of adapy's extrude_face_along_normal — gives a curved
// plate (PlateCurved) its thickness. Falls back to the bare face on thickness 0,
// undefined normal, or prism failure (matches adapy's render-something policy).
ShapeHandle extrude_face_along_normal_impl(const ShapeHandle &sh, double thickness) {
    const TopoDS_Shape &shape = sh.topods();
    if (thickness == 0.0)
        return ShapeHandle(shape);
    TopExp_Explorer exp(shape, TopAbs_FACE);
    if (!exp.More())
        return ShapeHandle(shape);
    const TopoDS_Face sub_face = TopoDS::Face(exp.Current());
    Handle(Geom_Surface) surf = BRep_Tool::Surface(sub_face);
    Standard_Real umin = 0.0, umax = 1.0, vmin = 0.0, vmax = 1.0;
    BRepTools::UVBounds(sub_face, umin, umax, vmin, vmax);
    GeomLProp_SLProps props(surf, (umin + umax) / 2.0, (vmin + vmax) / 2.0, 1, 1e-7);
    if (!props.IsNormalDefined())
        return ShapeHandle(shape);
    const gp_Dir n = props.Normal();
    const gp_Vec vec(n.X() * thickness, n.Y() * thickness, n.Z() * thickness);
    BRepPrimAPI_MakePrism prism(shape, vec);
    if (!prism.IsDone())
        return ShapeHandle(shape);
    return ShapeHandle(prism.Shape());
}

// Build a swept profile from edge records. AREA → outer face minus inner void
// faces (solid cross-section). CURVE → the outer wire alone: matches OCC's
// make_profile_from_geom non-area path, where cutting a 1-D wire by a disjoint
// inner wire leaves the outer wire unchanged (so sweeping it yields the open
// lateral surface, e.g. a pipe-shell cylinder, not a filled tube).
TopoDS_Shape swept_profile(const std::vector<std::vector<double>> &outer,
                           const std::vector<std::vector<std::vector<double>>> &inners, bool is_area) {
    if (!is_area) {
        return wire_from_edges(outer, "outer");
    }
    TopoDS_Shape profile = face_from_edges(outer, "outer");
    for (std::size_t i = 0; i < inners.size(); ++i) {
        profile = BRepAlgoAPI_Cut(profile, face_from_edges(inners[i], "inners", static_cast<long>(i))).Shape();
    }
    return profile;
}

// Native ExtrudedAreaSolid (beams + plates + pipe-shell straights): port of
// adapy's make_extruded_area_shape_from_geom + make_profile_from_geom. Build
// the profile (AREA face or CURVE wire), prism-extrude +Z by depth, then place
// via the gp_Ax3 change-of-basis + translation (= transform_shape_to_pos).
ShapeHandle build_extruded_area_solid_impl(const std::vector<std::vector<double>> &outer,
                                           const std::vector<std::vector<std::vector<double>>> &inners,
                                           std::array<double, 3> loc, std::array<double, 3> axis,
                                           std::array<double, 3> ref_dir, double depth, bool is_area) {
    TopoDS_Shape profile = swept_profile(outer, inners, is_area);
    TopoDS_Shape solid = BRepPrimAPI_MakePrism(profile, gp_Vec(0.0, 0.0, depth)).Shape();
    return ShapeHandle(place_at(solid, loc, axis, ref_dir));
}

// Native ExtrudedAreaSolidTapered (tapered beams): port of adapy's
// make_extruded_area_shape_tapered_from_geom. Loft (BRepOffsetAPI_ThruSections)
// between the start profile wire (in the XY frame) and the end profile wire
// displaced by `depth` along `extruded_dir`, then place via the gp_Ax3
// change-of-basis. Only the outer wires are lofted — matches OCC, which takes
// wires()[0] of each profile face (inner voids are not carried through).
//
// THE END PROFILE FOLLOWS `extruded_dir`, and that is what makes an OBLIQUE
// frustum expressible. This used to translate the end wire along +Z
// unconditionally, so a solid whose extrusion direction was not its profile
// normal came out as a RIGHT frustum -- the same shape, silently, with no error
// anywhere. A truncated cone whose top circle is offset sideways from its base
// is the ordinary case for it.
//
// The second section is DISPLACED, not tilted: both stay parallel to the
// profile plane, so the placement below keeps the profile's own normal rather
// than `extruded_dir`.
ShapeHandle build_extruded_area_solid_tapered_impl(const std::vector<std::vector<double>> &outer_start,
                                                   const std::vector<std::vector<double>> &outer_end,
                                                   std::array<double, 3> loc, std::array<double, 3> axis,
                                                   std::array<double, 3> ref_dir, double depth,
                                                   std::array<double, 3> extruded_dir) {
    const double dlen = std::sqrt(extruded_dir[0] * extruded_dir[0] + extruded_dir[1] * extruded_dir[1] +
                                  extruded_dir[2] * extruded_dir[2]);
    if (dlen <= 1e-12) {
        // Refused rather than defaulted to +Z: a zero direction is a solid with
        // no length, and quietly substituting one would build a shape nobody
        // asked for.
        throw std::runtime_error("build_extruded_area_solid_tapered: zero-length extruded_direction");
    }
    const std::array<double, 3> offset = {extruded_dir[0] / dlen * depth, extruded_dir[1] / dlen * depth,
                                          extruded_dir[2] / dlen * depth};

    const TopoDS_Wire wire1 = wire_from_edges(outer_start, "outer_start");
    TopoDS_Wire wire2 = wire_from_edges(outer_end, "outer_end");
    wire2 = TopoDS::Wire(place_at(wire2, offset, {0.0, 0.0, 1.0}, {1.0, 0.0, 0.0}));

    BRepOffsetAPI_ThruSections ts(Standard_True); // is_solid
    ts.AddWire(wire1);
    ts.AddWire(wire2);
    ts.Build();
    if (!ts.IsDone()) {
        throw std::runtime_error("build_extruded_area_solid_tapered: ThruSections failed");
    }
    return ShapeHandle(place_at(ts.Shape(), loc, axis, ref_dir));
}

// A full torus about `axis`, of `major_radius` and `minor_radius`. STEP AP242
// `torus`; there is no IFC CSG equivalent, which is why the solid carries the
// STEP attribute names.
//
// An Axis1Placement fixes the axis but not a direction in the plane normal to
// it, and a full revolution does not need one: every starting direction gives
// the same solid. A PARTIAL sweep does, and that is a RevolvedAreaSolid of a
// circular profile rather than this.
//
// `minor_radius` may equal or exceed `major_radius`; OCC builds the
// self-intersecting spindle form rather than refusing, and that is the surface
// STEP describes.
ShapeHandle build_torus_impl(std::array<double, 3> loc, std::array<double, 3> axis, double major_radius,
                             double minor_radius) {
    const gp_Ax2 ax2(gp_Pnt(loc[0], loc[1], loc[2]), gp_Dir(axis[0], axis[1], axis[2]));
    return ShapeHandle(BRepPrimAPI_MakeTorus(ax2, major_radius, minor_radius).Shape());
}

// Generic loft: thread a ruled (or smooth) solid/shell through a sequence of
// closed polygon section profiles with BRepOffsetAPI_ThruSections. Port of
// adapy's ada.api.loft.loft_profiles. Each profile is a list of 3D points;
// the polygon is closed implicitly (last→first edge added).
ShapeHandle loft_profiles_impl(const std::vector<std::vector<std::array<double, 3>>> &profiles, bool ruled,
                               bool solid) {
    if (profiles.size() < 2) {
        throw std::runtime_error("loft_profiles: need at least 2 profiles");
    }
    BRepOffsetAPI_ThruSections ts(solid, ruled);
    for (const auto &poly : profiles) {
        if (poly.size() < 2) {
            throw std::runtime_error("loft_profiles: a profile needs at least 2 points");
        }
        BRepBuilderAPI_MakeWire wm;
        for (std::size_t i = 0; i < poly.size(); ++i) {
            const auto &a = poly[i];
            const auto &b = poly[(i + 1) % poly.size()];
            wm.Add(BRepBuilderAPI_MakeEdge(gp_Pnt(a[0], a[1], a[2]), gp_Pnt(b[0], b[1], b[2])).Edge());
        }
        wm.Build();
        ts.AddWire(wm.Wire());
    }
    ts.Build();
    if (!ts.IsDone()) {
        throw std::runtime_error("loft_profiles: ThruSections failed");
    }
    return ShapeHandle(ts.Shape());
}

// Boolean-intersect a shape with a finite planar face (cross-section). Port of
// adapy's ada.api.loft.intersect_with_plane: build a `2*size` square face on
// the plane (origin, normal) and common it with the shape. `size` must exceed
// the shape's lateral extent so the result is the full cross-section.
ShapeHandle section_with_plane_impl(const ShapeHandle &shape, std::array<double, 3> origin,
                                    std::array<double, 3> normal, double size) {
    const gp_Pln pln(gp_Pnt(origin[0], origin[1], origin[2]), gp_Dir(normal[0], normal[1], normal[2]));
    const TopoDS_Shape face = BRepBuilderAPI_MakeFace(pln, -size, size, -size, size).Face();
    return ShapeHandle(BRepAlgoAPI_Common(shape.topods(), face).Shape());
}

// Write shapes (with per-shape name + color) to a STEP file via the OCAF/XCAF
// document model (adacpp's bundled OCCT). Backs adapy's StepWriter under the
// adacpp CAD backend, so STEP export needs no pythonocc.
// Serialize a shape to OCCT's BRepTools_ShapeSet text form (FormatNb 2), the
// same string adapy's pyocc path produces via serialize_shape_via_shapeset and
// feeds to ifcopenshell.geom.serialise. Lets the IFC tessellation fallback work
// under the adacpp backend (ifcopenshell's wasm wheel ships no occ_utils, and
// the shape here is an adacpp handle, not a pythonocc TopoDS). The BREP string
// crosses the module boundary as plain text — no OCC object is shared, so the
// two private OCCT copies never interpose.
std::string serialize_brep_impl(const ShapeHandle &sh) {
    BRepTools_ShapeSet ss;
    ss.SetFormatNb(2);
    ss.Add(sh.topods());
    std::ostringstream oss;
    ss.Write(oss);
    return oss.str();
}

void write_step_impl(const std::vector<ShapeHandle> &shapes, const std::vector<std::string> &names,
                     const std::vector<std::array<double, 3>> &colors, const std::string &filename,
                     const std::string &unit, const std::string &schema) {
    std::vector<TopoDS_Shape> tshapes;
    tshapes.reserve(shapes.size());
    for (const auto &s : shapes)
        tshapes.push_back(s.topods());
    std::vector<Color> cs;
    cs.reserve(colors.size());
    for (const auto &c : colors) {
        cs.emplace_back(static_cast<float>(c[0]), static_cast<float>(c[1]), static_cast<float>(c[2]), 1.0f);
    }
    write_shapes_to_step(filename, tshapes, names, cs, unit, schema, "Assembly");
}

void write_step_solids_impl(const std::vector<ShapeHandle> &shapes, const std::vector<std::string> &names,
                            const std::string &filename, const std::string &unit,
                            const std::optional<std::vector<std::array<double, 3>>> &colors,
                            const std::string &file_name, const std::string &description, const std::string &author,
                            const std::string &organization, const std::optional<std::string> &assembly_name,
                            const std::string &schema) {
    std::vector<TopoDS_Shape> tshapes;
    tshapes.reserve(shapes.size());
    for (const auto &s : shapes)
        tshapes.push_back(s.topods());
    std::vector<Color> cs;
    if (colors) {
        for (const auto &c : *colors)
            cs.emplace_back(static_cast<float>(c[0]), static_cast<float>(c[1]), static_cast<float>(c[2]), 1.0f);
    }
    nb::gil_scoped_release release;
    write_named_solids_to_step(filename, tshapes, names, cs, unit, file_name, description, author, organization,
                               assembly_name.value_or(std::string()), schema);
}

nb::list analyze_edge_validity_impl(const ShapeHandle &sh, int n_shortest, double short_factor, double width_factor,
                                    int samples) {
    namespace ea = adacpp::edge_analysis;
    ea::Options opt;
    opt.n_shortest = n_shortest;
    opt.short_factor = short_factor;
    opt.width_factor = width_factor;
    opt.samples = std::max(samples, 2);
    std::vector<ea::BodyReport> reports;
    {
        nb::gil_scoped_release release;
        reports = ea::analyze(sh.topods(), opt);
    }
    auto ints = [](const std::vector<int> &v) {
        nb::list l;
        for (const int i : v)
            l.append(i);
        return l;
    };
    nb::list out;
    for (const ea::BodyReport &r : reports) {
        nb::dict d;
        d["index"] = r.index;
        d["kind"] = r.kind;
        d["n_faces"] = r.n_faces;
        d["n_edges"] = r.n_edges;
        d["n_vertices"] = r.n_vertices;
        d["valid"] = r.valid;
        nb::dict status;
        for (const auto &[name, count] : r.check_status)
            status[name.c_str()] = count;
        d["check_status"] = status;
        nb::list edges;
        for (const ea::EdgeInfo &e : r.edges) {
            nb::dict ed;
            ed["index"] = e.index;
            ed["length"] = e.length;
            ed["tolerance"] = e.tolerance;
            ed["max_deviation"] = e.max_deviation;
            ed["n_faces"] = e.n_faces;
            ed["n_uses"] = e.n_uses;
            ed["degenerated"] = e.degenerated;
            ed["midpoint"] = nb::make_tuple(e.midpoint[0], e.midpoint[1], e.midpoint[2]);
            edges.append(ed);
        }
        d["edges"] = edges;
        d["max_deviation"] = r.max_deviation;
        d["deviation_over_tolerance"] = ints(r.deviation_over_tolerance);
        d["shortest_edges"] = ints(r.shortest_edges);
        d["short_edges"] = ints(r.short_edges);
        nb::list dups;
        for (const ea::DuplicateEdge &x : r.duplicate_edges) {
            nb::dict dd;
            dd["edges"] = nb::make_tuple(x.a, x.b);
            dd["shared_vertices"] = x.shared_vertices;
            dd["max_distance"] = x.max_distance;
            dups.append(dd);
        }
        d["duplicate_edges"] = dups;
        nb::list backs;
        for (const ea::Backtrack &x : r.backtracking_loops) {
            nb::dict bd;
            bd["face"] = x.face;
            bd["wire"] = x.wire;
            bd["edges"] = nb::make_tuple(x.edge_a, x.edge_b);
            bd["same_edge"] = x.same_edge;
            backs.append(bd);
        }
        d["backtracking_loops"] = backs;
        nb::list widths;
        for (const ea::FaceWidth &x : r.zero_width_faces) {
            nb::dict wd;
            wd["face"] = x.face;
            wd["area"] = x.area;
            wd["perimeter"] = x.perimeter;
            wd["width"] = x.width;
            wd["tolerance"] = x.tolerance;
            widths.append(wd);
        }
        d["zero_width_faces"] = widths;
        d["min_face_width"] = r.min_face_width;
        d["min_width_face"] = r.min_width_face;
        d["odd_edges"] = ints(r.odd_edges);
        d["closed"] = r.closed;
        out.append(d);
    }
    return out;
}

// Native RevolvedAreaSolid (pipe-shell elbows): port of adapy's
// make_revolved_area_shape_from_geom. Build the profile (AREA face or CURVE
// wire), place it at the swept_area position, then revolve around the
// world-space axis (axis_loc, axis_dir) by `angle_deg` degrees. No final
// placement — the revolve already lands in world space.
ShapeHandle build_revolved_area_solid_impl(const std::vector<std::vector<double>> &outer,
                                           const std::vector<std::vector<std::vector<double>>> &inners,
                                           std::array<double, 3> loc, std::array<double, 3> axis,
                                           std::array<double, 3> ref_dir, std::array<double, 3> axis_loc,
                                           std::array<double, 3> axis_dir, double angle_deg, bool is_area) {
    TopoDS_Shape profile = swept_profile(outer, inners, is_area);
    profile = place_at(profile, loc, axis, ref_dir);
    const gp_Ax1 rev_axis(gp_Pnt(axis_loc[0], axis_loc[1], axis_loc[2]), gp_Dir(axis_dir[0], axis_dir[1], axis_dir[2]));
    const double angle_rad = angle_deg * 0.017453292519943295;
    TopoDS_Shape shape = BRepPrimAPI_MakeRevol(profile, rev_axis, angle_rad).Shape();
    return ShapeHandle(shape);
}

// Native FixedReferenceSweptAreaSolid (PrimSweep / pipe bends): port of adapy's
// make_fixed_reference_swept_area_shape_from_geom. Sweep the profile *wire*
// (the swept_area outer curve, already positioned in 3D at the directrix
// start) along the directrix spine with BRepOffsetAPI_MakePipeShell, using the
// round-corner transition for clean bends, then make a solid and translate to
// the position location. Inner voids are not swept (matches OCC, which only
// extracts the outer wire from the profile face).
ShapeHandle build_fixed_reference_swept_area_solid_impl(const std::vector<std::vector<double>> &directrix,
                                                        const std::vector<std::vector<double>> &profile_outer,
                                                        std::array<double, 3> loc) {
    const TopoDS_Wire spine = wire_from_edges(directrix, "directrix");
    const TopoDS_Wire profile_wire = wire_from_edges(profile_outer, "profile_outer");

    BRepOffsetAPI_MakePipeShell mps(spine);
    mps.SetTransitionMode(BRepBuilderAPI_RoundCorner);
    mps.Add(profile_wire, Standard_True, Standard_False); // with contact, no correction
    mps.Build();
    mps.MakeSolid();
    TopoDS_Shape solid = mps.Shape();

    gp_Trsf tr;
    tr.SetTranslation(gp_Vec(loc[0], loc[1], loc[2]));
    return ShapeHandle(BRepBuilderAPI_Transform(solid, tr, true).Shape());
}

// Native IfcSweptDiskSolid (pipes / rods): sweep a circular disk (optionally
// annular) along the directrix. Port of adapy's make_swept_disk_solid_from_geom
// — the disk is placed at the spine start, normal to the start tangent, and
// MakePipeShell keeps it perpendicular along the spine; an inner radius is swept
// the same way and cut out. The directrix arrives as edge records (so any curve
// kind adapy can encode — line/arc/composite — works uniformly).
ShapeHandle build_swept_disk_solid_impl(const std::vector<std::vector<double>> &directrix, double radius,
                                        double inner_radius) {
    const TopoDS_Wire spine = wire_from_edges(directrix, "directrix");

    // Start point + tangent of the spine (a circle is rotationally symmetric, so
    // the tangent sign is irrelevant — only the plane it defines matters).
    TopExp_Explorer exp(spine, TopAbs_EDGE);
    if (!exp.More())
        throw std::runtime_error("build_swept_disk_solid: empty directrix");
    const TopoDS_Edge first_edge = TopoDS::Edge(exp.Current());
    BRepAdaptor_Curve adaptor(first_edge);
    gp_Pnt p0;
    gp_Vec d0;
    adaptor.D1(adaptor.FirstParameter(), p0, d0);
    if (d0.Magnitude() < 1e-12)
        throw std::runtime_error("build_swept_disk_solid: degenerate start tangent");
    const gp_Ax2 disk_axis(p0, gp_Dir(d0));

    auto sweep = [&](double r) -> TopoDS_Shape {
        const TopoDS_Edge circ_edge = BRepBuilderAPI_MakeEdge(gp_Circ(disk_axis, circle_radius_or_throw(r))).Edge();
        const TopoDS_Wire profile = BRepBuilderAPI_MakeWire(circ_edge).Wire();
        BRepOffsetAPI_MakePipeShell mps(spine);
        mps.SetTransitionMode(BRepBuilderAPI_RoundCorner);
        mps.Add(profile, Standard_True, Standard_False);
        mps.Build();
        mps.MakeSolid();
        return mps.Shape();
    };

    TopoDS_Shape solid = sweep(radius);
    if (inner_radius > 0.0) {
        solid = BRepAlgoAPI_Cut(solid, sweep(inner_radius)).Shape();
    }
    return ShapeHandle(solid);
}

// ----------------------------------------------------------------------------
// cut_surfaces — extract polyline boundaries of CSG cut faces (native port of
// adapy's ada.occ.cut_surfaces_occ). Self-contained in adacpp's own OCCT; does
// not touch pythonocc. Returns the same plain-data contract:
//   [(surface_type, (nx,ny,nz),
//     [(edge_type, [(x,y,z)...])...],   # outer edges
//     [(x,y,z)...],                     # outer polyline
//     [[(x,y,z)...]...])]               # inner polylines
// ----------------------------------------------------------------------------

using Pt3 = std::array<double, 3>;
using EdgeData = std::tuple<std::string, std::vector<Pt3>>;
using SurfData = std::tuple<std::string, Pt3, std::vector<EdgeData>, std::vector<Pt3>, std::vector<std::vector<Pt3>>>;

std::string cs_surface_type_name(const TopoDS_Face &face) {
    BRepAdaptor_Surface surf(face, Standard_True);
    switch (surf.GetType()) {
    case GeomAbs_Plane:
        return "Plane";
    case GeomAbs_Cylinder:
        return "Cylinder";
    case GeomAbs_Cone:
        return "Cone";
    case GeomAbs_Sphere:
        return "Sphere";
    default:
        return "Other";
    }
}

Pt3 cs_face_normal(const TopoDS_Face &face) {
    BRepAdaptor_Surface surf(face, Standard_True);
    Pt3 d;
    if (surf.GetType() == GeomAbs_Plane) {
        const gp_Dir n = surf.Plane().Axis().Direction();
        d = {n.X(), n.Y(), n.Z()};
    } else {
        const double um = 0.5 * (surf.FirstUParameter() + surf.LastUParameter());
        const double vm = 0.5 * (surf.FirstVParameter() + surf.LastVParameter());
        gp_Pnt p;
        gp_Vec du, dv;
        surf.D1(um, vm, p, du, dv);
        gp_Vec n = du.Crossed(dv);
        if (n.Magnitude() < 1e-12)
            return {0.0, 0.0, 1.0};
        n.Normalize();
        d = {n.X(), n.Y(), n.Z()};
    }
    if (face.Orientation() == TopAbs_REVERSED) {
        d[0] = -d[0];
        d[1] = -d[1];
        d[2] = -d[2];
    }
    return d;
}

std::string cs_curve_type_name(const BRepAdaptor_Curve &c) {
    switch (c.GetType()) {
    case GeomAbs_Line:
        return "Line";
    case GeomAbs_Circle:
        return "Circle";
    case GeomAbs_Ellipse:
        return "Ellipse";
    case GeomAbs_Hyperbola:
        return "Hyperbola";
    case GeomAbs_Parabola:
        return "Parabola";
    case GeomAbs_BezierCurve:
        return "BezierCurve";
    case GeomAbs_BSplineCurve:
        return "BSplineCurve";
    case GeomAbs_OffsetCurve:
        return "OffsetCurve";
    default:
        return "Other";
    }
}

std::vector<Pt3> cs_edge_to_points(const TopoDS_Edge &edge, double deflection) {
    BRepAdaptor_Curve c(edge);
    std::vector<Pt3> pts;
    if (c.GetType() != GeomAbs_Line) {
        GCPnts_UniformDeflection sampler(c, deflection);
        if (sampler.IsDone() && sampler.NbPoints() >= 2) {
            for (Standard_Integer i = 1; i <= sampler.NbPoints(); ++i) {
                const gp_Pnt p = sampler.Value(i);
                pts.push_back({p.X(), p.Y(), p.Z()});
            }
            return pts;
        }
    }
    const gp_Pnt p0 = c.Value(c.FirstParameter());
    const gp_Pnt p1 = c.Value(c.LastParameter());
    pts.push_back({p0.X(), p0.Y(), p0.Z()});
    pts.push_back({p1.X(), p1.Y(), p1.Z()});
    return pts;
}

double cs_point_dist(const Pt3 &a, const Pt3 &b) {
    const double dx = a[0] - b[0], dy = a[1] - b[1], dz = a[2] - b[2];
    return std::sqrt(dx * dx + dy * dy + dz * dz);
}

std::vector<EdgeData> cs_wire_to_edges(const TopoDS_Wire &wire, double deflection, double tol) {
    std::vector<EdgeData> edges;
    for (BRepTools_WireExplorer ex(wire); ex.More(); ex.Next()) {
        const TopoDS_Edge edge = ex.Current();
        const std::string etype = cs_curve_type_name(BRepAdaptor_Curve(edge));
        std::vector<Pt3> pts = cs_edge_to_points(edge, deflection);
        if (ex.Orientation() == TopAbs_REVERSED)
            std::reverse(pts.begin(), pts.end());
        if (!edges.empty() && !pts.empty()) {
            const auto &prev = std::get<1>(edges.back());
            if (cs_point_dist(prev.back(), pts.front()) <= tol)
                pts.front() = prev.back();
        }
        if (pts.size() >= 2)
            edges.emplace_back(etype, std::move(pts));
    }
    return edges;
}

std::vector<Pt3> cs_edges_to_polyline(const std::vector<EdgeData> &edges, double tol) {
    std::vector<Pt3> poly;
    for (const auto &e : edges) {
        const auto &pts = std::get<1>(e);
        if (poly.empty()) {
            poly.insert(poly.end(), pts.begin(), pts.end());
        } else if (cs_point_dist(poly.back(), pts.front()) <= tol) {
            poly.insert(poly.end(), pts.begin() + 1, pts.end());
        } else {
            poly.insert(poly.end(), pts.begin(), pts.end());
        }
    }
    if (poly.size() >= 2 && cs_point_dist(poly.front(), poly.back()) <= tol)
        poly.pop_back();
    return poly;
}

ShapeHandle make_halfspace_impl(std::array<double, 3> origin, std::array<double, 3> normal, bool flip) {
    const gp_Pln pln(gp_Pnt(origin[0], origin[1], origin[2]), gp_Dir(normal[0], normal[1], normal[2]));
    const TopoDS_Face face = BRepBuilderAPI_MakeFace(pln).Face();
    const double off = flip ? -1.0 : 1.0;
    const gp_Pnt ref(origin[0] + normal[0] * off, origin[1] + normal[1] * off, origin[2] + normal[2] * off);
    return ShapeHandle(BRepPrimAPI_MakeHalfSpace(face, ref).Solid());
}

// The outline of a face as plain data; nothing if it has less than three points.
std::optional<SurfData> cs_face_data(const ShapeHandle &face, double deflection, double tol) {
    const TopoDS_Face rf = TopoDS::Face(face.topods());
    const TopoDS_Wire outer_wire = BRepTools::OuterWire(rf);
    std::vector<EdgeData> outer_edges = cs_wire_to_edges(outer_wire, deflection, tol);
    std::vector<Pt3> outer = cs_edges_to_polyline(outer_edges, tol);
    if (outer.size() < 3)
        return std::nullopt;

    std::vector<std::vector<Pt3>> inners;
    for (TopExp_Explorer we(rf, TopAbs_WIRE); we.More(); we.Next()) {
        const TopoDS_Wire w = TopoDS::Wire(we.Current());
        if (w.IsSame(outer_wire))
            continue;
        inners.push_back(cs_edges_to_polyline(cs_wire_to_edges(w, deflection, tol), tol));
    }
    return SurfData(cs_surface_type_name(rf), cs_face_normal(rf), std::move(outer_edges), std::move(outer),
                    std::move(inners));
}

std::vector<SurfData> cut_surfaces_impl(const ShapeHandle &solid, const std::vector<ShapeHandle> &cutters,
                                        double deflection, double tol, std::optional<nb::list> report) {
    namespace occt = adacpp::kernel::occt;
    std::vector<adacpp::kernel::Shape> tools;
    tools.reserve(cutters.size());
    for (const ShapeHandle &c : cutters)
        tools.push_back(occt::from_handle(c));
    const auto cut = adacpp::kernel::cut_in_turn(*adacpp::kernel::exact_kernel(), occt::from_handle(solid), tools);
    if (!cut)
        throw std::runtime_error(cut.error().code == adacpp::kernel::Error::Code::BadInput
                                     ? "cut_surfaces: boolean cut failed"
                                     : cut.error().detail);
    for (size_t i = 0; i < cut->reports.size(); ++i)
        tell(cut->reports[i], "cut_surfaces: the cut by cutter " + std::to_string(i), report);

    std::vector<SurfData> out;
    for (const adacpp::kernel::Shape &face : cut->tool_faces)
        if (auto data = cs_face_data(occt::to_handle(face), deflection, tol))
            out.push_back(std::move(*data));
    return out;
}

// Planar face → (origin, normal); std::nullopt (→ Python None) if non-planar.
std::optional<std::pair<std::array<double, 3>, std::array<double, 3>>> face_plane_impl(const ShapeHandle &face_sh) {
    const TopoDS_Shape &s = face_sh.topods();
    if (s.IsNull() || s.ShapeType() != TopAbs_FACE) {
        return std::nullopt;
    }
    BRepAdaptor_Surface surf(TopoDS::Face(s), Standard_True);
    if (surf.GetType() != GeomAbs_Plane) {
        return std::nullopt;
    }
    const gp_Pln pln = surf.Plane();
    const gp_Pnt loc = pln.Location();
    const gp_Dir nrm = pln.Axis().Direction();
    return std::make_pair(std::array<double, 3>{loc.X(), loc.Y(), loc.Z()},
                          std::array<double, 3>{nrm.X(), nrm.Y(), nrm.Z()});
}

// merge cleanup: meshopt_simplify (LockBorder) toward threshold*index_count within
// target_error, then drop degenerate tris + compact. Returns (positions xyz-interleaved, indices).
std::pair<std::vector<float>, std::vector<uint32_t>> meshopt_simplify_mesh_impl(const std::vector<float> &positions,
                                                                                const std::vector<uint32_t> &indices,
                                                                                float threshold, float target_error) {
    ngeom::SimplifiedMesh r = ngeom::meshopt_simplify_mesh(positions, indices, threshold, target_error);
    return {std::move(r.positions), std::move(r.indices)};
}

// EXT_meshopt_compression codecs (replace the sdist-only PyPI `meshoptimizer`). The adapy GLB
// packer feeds raw bytes; we wrap the vendored meshoptimizer C encoder/decoder.
// Arguments come from Python, so each is checked here: meshoptimizer only asserts on them, and reads
// count x stride bytes of whatever it is given.
void meshopt_check_vertex_args(size_t have, size_t count, size_t stride, bool encode) {
    if (stride == 0 || stride > 256 || stride % 4 != 0)
        throw std::invalid_argument("meshopt vertex buffer: stride " + std::to_string(stride) +
                                    " is not a multiple of 4 in 4..256");
    if (count > SIZE_MAX / 2 / stride)
        throw std::invalid_argument("meshopt vertex buffer: count x stride overflows");
    if (encode && have < count * stride)
        throw std::invalid_argument("meshopt vertex buffer: data has " + std::to_string(have) + " bytes, " +
                                    std::to_string(count) + " x " + std::to_string(stride) + " needs " +
                                    std::to_string(count * stride));
}
nb::bytes meshopt_encode_vertex_buffer_impl(nb::bytes data, size_t count, size_t stride) {
    meshopt_check_vertex_args(data.size(), count, stride, true);
    auto v = ngeom::meshopt_encode_vertices(data.c_str(), count, stride);
    return nb::bytes(reinterpret_cast<const char *>(v.data()), v.size());
}
nb::bytes meshopt_encode_index_sequence_impl(nb::bytes idx, size_t count, size_t vertex_count) {
    if (count > SIZE_MAX / 8 || idx.size() < count * 4)
        throw std::invalid_argument("meshopt index sequence: data has " + std::to_string(idx.size()) + " bytes, " +
                                    std::to_string(count) + " uint32 indices need more");
    auto v = ngeom::meshopt_encode_indices(reinterpret_cast<const uint32_t *>(idx.c_str()), count, vertex_count);
    return nb::bytes(reinterpret_cast<const char *>(v.data()), v.size());
}
nb::bytes meshopt_decode_vertex_buffer_impl(nb::bytes enc, size_t count, size_t stride) {
    meshopt_check_vertex_args(0, count, stride, false);
    auto v =
        ngeom::meshopt_decode_vertices(reinterpret_cast<const unsigned char *>(enc.c_str()), enc.size(), count, stride);
    if (v.size() != count * stride) // empty for count > 0: the data does not decode
        throw std::invalid_argument("meshopt vertex buffer failed to decode (corrupt data, or not " +
                                    std::to_string(count) + " x " + std::to_string(stride) + " bytes)");
    return nb::bytes(reinterpret_cast<const char *>(v.data()), v.size());
}
nb::bytes meshopt_decode_index_sequence_impl(nb::bytes enc, size_t count, size_t index_size) {
    if (index_size != 2 && index_size != 4)
        throw std::invalid_argument("meshopt index sequence: index_size " + std::to_string(index_size) +
                                    " is not 2 or 4");
    if (count > SIZE_MAX / 2 / index_size)
        throw std::invalid_argument("meshopt index sequence: count x index_size overflows");
    auto v = ngeom::meshopt_decode_indices(reinterpret_cast<const unsigned char *>(enc.c_str()), enc.size(), count,
                                           index_size);
    if (v.size() != count * index_size)
        throw std::invalid_argument("meshopt index sequence failed to decode (corrupt data, or not " +
                                    std::to_string(count) + " indices)");
    return nb::bytes(reinterpret_cast<const char *>(v.data()), v.size());
}

} // namespace

// B-rep file→file writers (STEP↔IFC) moved to a shared dep-free header so the embind wasm writer
// (brep_writer_wasm.cpp) reuses ONE implementation. Brings emit_solid_ifc / emit_spatial_tree /
// ifc_header_block / write_ifc_file_impl / step_header_block / emit_solid_step / emit_step_assembly_tree
// / write_ifc_to_step_impl (+ IfcPath / IfcPath2) into scope for the nb:: writers that still call them.
using namespace adacpp::brep_convert;

// Native IFC writer from NGEOM blobs (the lazy ShapeStore form) + their out-of-band metadata (colour,
// world transforms, spatial paths). The ada-object-model counterpart of write_ifc_file_impl (which
// reads a STEP file): decode each blob to its NgeomRoot(s), re-attach the passed metadata (the blob
// carries geometry + root.id only), and emit the SAME IfcAdvancedBrep + IfcStyledItem + spatial tree.
// This is what makes a fully native Assembly.to_ifc(writer="native") possible — no STEP round-trip.
static adacpp::ifc_emit::FileStats
blobs_to_ifc_impl(const std::vector<nb::bytes> &blobs, const std::vector<std::array<float, 4>> &colors,
                  const std::vector<std::vector<std::array<float, 16>>> &transforms,
                  const std::vector<std::vector<std::vector<std::pair<int, std::string>>>> &paths,
                  const std::string &out_path, const std::string &schema, double unit_scale) {
    using namespace adacpp::ifc_emit;
    FileStats fs;
    fs.unit_scale = unit_scale;
    std::FILE *fp = std::fopen(out_path.c_str(), "wb");
    if (!fp)
        return fs;
    std::string buf;
    buf.reserve(1 << 22);
    auto flush = [&](bool force) {
        if (buf.size() >= (4u << 20) || force) {
            std::fwrite(buf.data(), 1, buf.size(), fp);
            buf.clear();
        }
    };
    buf += ifc_header_block(schema, unit_scale);
    BrepEmitter em(100, nullptr, 2.0, 20.0);
    std::vector<long> proxies;
    std::vector<IfcPath> proxy_paths;
    long sid = 0, refused = 0;
    for (size_t i = 0; i < blobs.size(); ++i) {
        adacpp::ngeom::NgeomDoc doc =
            adacpp::ngeom::decode(reinterpret_cast<const uint8_t *>(blobs[i].c_str()), blobs[i].size());
        for (adacpp::ngeom::NgeomRoot &root : doc.roots) {
            ++sid;
            ++fs.solids_in;
            if (i < colors.size() && colors[i][3] >= 0.0f) { // alpha<0 sentinel => no colour
                root.has_color = true;
                root.cr = colors[i][0];
                root.cg = colors[i][1];
                root.cb = colors[i][2];
                root.ca = colors[i][3];
            }
            if (i < transforms.size())
                root.transforms = transforms[i];
            if (i < paths.size())
                root.instance_paths = paths[i];
            refused += emit_solid_ifc(em, buf, root, sid, (uint64_t) sid, proxies, &proxy_paths, fs);
        }
        flush(false);
    }
    emit_spatial_tree(buf, [&]() { return em.alloc_id(); }, proxies, proxy_paths);
    buf += "ENDSEC;\nEND-ISO-10303-21;\n";
    flush(true);
    std::fclose(fp);
    fs.geom = em.stats();
    if (refused)
        fs.geom.drop_reasons[IFC_PLACEMENT_REFUSED] += refused;
    return fs;
}

// Phase 3: PARALLEL STEP->IFC. Mirrors the mesh/glb harness — one shared StreamIndex, per-worker
// Resolver (copy_metadata_from), LPT scheduling, per-worker temp lanes. IFC's single global id space
// is handled by giving solid at LPT-index i a DISJOINT id block [K + i*STRIDE, K + (i+1)*STRIDE)
// (STRIDE sized from the max face count + slack; gaps are legal in SPF) — so workers never collide
// and no renumbering pass is needed. NO parse_cache_ bounding (that races multi-threaded — the
// fc37d71 segfault); per-worker clear_geom_cache() per solid bounds memory the safe way. Final pass
// (single-threaded): header + concat lanes + one IfcRelContainedInSpatialStructure over all proxies.
static adacpp::ifc_emit::FileStats write_ifc_file_parallel_impl(const std::string &in_path, const std::string &out_path,
                                                                const std::string &schema, double deflection,
                                                                double angular_deg, int num_threads, long max_solids) {
    using namespace adacpp::ifc_emit;
    using adacpp::ngeom::NgeomRoot;
    FileStats fs;
    adacpp::prof::StepProfiler prof("stream_step_to_ifc(par)");
    adacpp::tune_malloc_for_streaming();
    auto idx = adacpp::step::StreamIndex::from_file(in_path);
    prof.phase("scan_index");
    adacpp::step::Resolver master(idx);
    master.build_metadata(idx.lists);
    fs.unit_scale = master.unit_scale();
    prof.phase("metadata");

    std::vector<long> roots(idx.lists.roots.begin(), idx.lists.roots.end());
    if (max_solids > 0 && (long) roots.size() > max_solids)
        roots.resize(max_solids);
    // LPT order (one cost-estimate pass) — load-balance the heavy solids first.
    {
        std::vector<std::pair<size_t, long>> cost;
        cost.reserve(roots.size());
        for (long sid : roots)
            cost.emplace_back(master.solid_cost_estimate(sid), sid);
        master.clear_geom_cache();
        std::sort(cost.begin(), cost.end(), [](const auto &a, const auto &b) { return a.first > b.first; });
        for (size_t i = 0; i < cost.size(); ++i)
            roots[i] = cost[i].second;
    }
    prof.phase("lpt_order");
    // ids #1..#K are the shared header block (units, Project + root IfcSpatialZone + rel)
    const long K = ifc_header_last_id(fs.unit_scale);
    // Robust global id allocation: each solid is emitted with LOCAL ids (1..n), then a contiguous
    // block of n ids is reserved atomically and the solid's text is renumbered by the block base.
    // No STRIDE guessing, no overflow, compact ids — correct regardless of per-face entity counts.
    std::atomic<long> id_counter{K + 1};

    int nth = num_threads > 0 ? num_threads : (int) adacpp::effective_concurrency();
    if (nth > (int) roots.size())
        nth = std::max(1, (int) roots.size());

    std::string tmpl = adacpp::temp_template("adacpp_ifc");
    char *dir = ::mkdtemp(tmpl.data());
    if (!dir)
        return fs;
    std::string tdir = dir;
    const adacpp::TempDirGuard tdir_guard(tdir); // when a worker's error leaves here
    struct Lane {
        ~Lane() {
            if (fp)
                std::fclose(fp);
        }
        std::FILE *fp = nullptr;
        std::string path, buf;
        std::vector<long> proxies;
        std::vector<IfcPath> proxy_paths; // assembly path per proxy (parallel to proxies)
        EmitStats stats;
        BodyCounts bodies;
    };
    std::vector<Lane> lanes(nth);
    for (int t = 0; t < nth; ++t) {
        lanes[t].path = tdir + "/lane_" + std::to_string(t) + ".ifc";
        lanes[t].fp = std::fopen(lanes[t].path.c_str(), "wb");
        lanes[t].buf.reserve(1 << 22);
    }
    std::atomic<size_t> next{0};
    std::atomic<long> solids_in{0};

    auto worker = [&](int t) {
        // All profiling costs vanish when ADACPP_STEP_PROFILE is unset: prof.solid()
        // early-returns on one bool, and the per-thread timestamps are guarded here.
        const bool prof_on = prof.on();
        auto w0 = prof_on ? std::chrono::steady_clock::now() : std::chrono::steady_clock::time_point{};
        size_t w_solids = 0;
        adacpp::step::Resolver r(idx);
        r.copy_metadata_from(master);
        Lane &L = lanes[t];
        std::string sb; // per-solid local-id buffer (renumbered into L.buf)
        auto flush = [&](bool force) {
            if (L.buf.size() >= (4u << 20) || force) {
                std::fwrite(L.buf.data(), 1, L.buf.size(), L.fp);
                L.buf.clear();
            }
        };
        int local = 0;
        for (;;) {
            size_t i = next.fetch_add(1, std::memory_order_relaxed);
            if (i >= roots.size())
                break;
            NgeomRoot root = r.resolve_root(roots[i]);
            solids_in.fetch_add(1, std::memory_order_relaxed);
            prof.solid(root.faces.size());
            ++w_solids;
            // Emit with LOCAL ids starting ABOVE the shared header block (K+1..), so shared refs
            // (#1..#K) are distinguishable and left intact by renumber. Then reserve a contiguous
            // global block of n ids atomically and shift the solid's local ids into it.
            sb.clear();
            BrepEmitter em(K, nullptr, deflection, angular_deg);
            std::vector<long> local_proxies;
            std::vector<IfcPath> local_paths;
            if (long n = emit_solid_ifc(em, sb, root, roots[i], (uint64_t) i, local_proxies, &local_paths, L.bodies))
                L.stats.drop_reasons[IFC_PLACEMENT_REFUSED] += n;
            for (const auto &[why, lost] : master.lost_places(roots[i]))
                L.stats.count(why, lost);
            long n = em.current_id() - K; // local ids K+1..K+n
            if (!local_proxies.empty()) {
                long gbase = id_counter.fetch_add(n, std::memory_order_relaxed); // reserve [gbase, gbase+n-1]
                long offset = gbase - (K + 1);                                   // local K+1 -> gbase
                renumber_into(L.buf, sb, offset, K);
                for (long p : local_proxies)
                    L.proxies.push_back(p + offset);
                for (auto &pth : local_paths)
                    L.proxy_paths.push_back(std::move(pth));
            }
            const EmitStats &s = em.stats();
            L.stats.add(s);
            r.clear_geom_cache();
            if (++local % 128 == 0)
                adacpp::mem_trim();
            flush(false);
        }
        if (r.degenerate_faces_skipped_ > 0)
            L.stats.drop_reasons["face:degenerate-skipped(read)"] += r.degenerate_faces_skipped_;
        flush(true);
        std::fclose(L.fp);
        L.fp = nullptr;
        if (prof_on)
            prof.thread_done(
                t, std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - w0).count(), w_solids);
    };
    adacpp::run_workers(nth, next, worker);
    prof.phase("emit_lanes(parallel)");

    // assemble: header + concat lanes (ids globally disjoint) + containment over all proxies.
    std::FILE *out_fp = std::fopen(out_path.c_str(), "wb");
    if (!out_fp) {
        std::filesystem::remove_all(tdir);
        return fs;
    }
    std::string hdr = ifc_header_block(schema, master.unit_scale());
    std::fwrite(hdr.data(), 1, hdr.size(), out_fp);
    std::vector<long> all_proxies;
    std::vector<IfcPath> all_paths;
    std::vector<char> io(1 << 20);
    for (int t = 0; t < nth; ++t) {
        Lane &L = lanes[t];
        std::FILE *lf = std::fopen(L.path.c_str(), "rb");
        if (lf) {
            size_t n;
            while ((n = std::fread(io.data(), 1, io.size(), lf)) > 0)
                std::fwrite(io.data(), 1, n, out_fp);
            std::fclose(lf);
        }
        all_proxies.insert(all_proxies.end(), L.proxies.begin(), L.proxies.end());
        for (auto &pth : L.proxy_paths)
            all_paths.push_back(std::move(pth));
        fs.add_bodies(L.bodies);
        fs.geom.add(L.stats);
    }
    fs.solids_in = solids_in.load() - fs.surfaces_only;
    // Nested IfcElementAssembly tree over all proxies (ids from the shared atomic counter).
    std::string tree;
    emit_spatial_tree(tree, [&]() { return id_counter.fetch_add(1); }, all_proxies, all_paths);
    std::fwrite(tree.data(), 1, tree.size(), out_fp);
    const char *foot = "ENDSEC;\nEND-ISO-10303-21;\n";
    std::fwrite(foot, 1, std::strlen(foot), out_fp);
    std::fclose(out_fp);
    std::filesystem::remove_all(tdir);
    prof.phase("assemble+write");
    return fs;
}

// Cross-format parity in ONE native parse: resolve every root a single time and run BOTH the
// STEP->IFC and STEP->STEP emitters over it, tallying each format's losslessness (solids/faces
// in-vs-out + drop reasons + placed-instance count) WITHOUT writing any output file. This is the
// fan-out of the two write_*_file_impl above: they each re-parse + re-resolve the whole model and
// serialise multi-GB output just so the parity check can count it; here the expensive per-solid
// resolve_root is shared and nothing is serialised to disk. Bounded memory (one resolved solid +
// a per-solid throwaway buffer per worker), parallel across roots.
struct ParityFormat : adacpp::ifc_emit::BodyCounts { // roots, by what they emitted in this format
    long instances = 0; // placed occurrences written (proxies / baked parts) — the parity metric
    adacpp::ifc_emit::EmitStats geom;
    void merge(const ParityFormat &o) {
        add_bodies(o);
        instances += o.instances;
        geom.add(o.geom);
    }
};

static void step_parity_impl(const std::string &in_path, double deflection, double angular_deg, int num_threads,
                             long max_solids, long &solids_in_out, long &total_instances_out, double &unit_scale_out,
                             ParityFormat &ifc_out, ParityFormat &step_out) {
    using adacpp::ngeom::NgeomRoot;
    using adacpp::step_emit::StepBrepEmitter;
    using namespace adacpp::ifc_emit;
    auto idx = adacpp::step::StreamIndex::from_file(in_path);
    adacpp::step::Resolver master(idx);
    master.build_metadata(idx.lists);
    unit_scale_out = master.unit_scale();
    std::vector<long> roots(idx.lists.roots.begin(), idx.lists.roots.end());
    if (max_solids > 0 && (long) roots.size() > max_solids)
        roots.resize(max_solids);
    {
        std::vector<std::pair<size_t, long>> cost;
        cost.reserve(roots.size());
        for (long sid : roots)
            cost.emplace_back(master.solid_cost_estimate(sid), sid);
        master.clear_geom_cache();
        std::sort(cost.begin(), cost.end(), [](const auto &a, const auto &b) { return a.first > b.first; });
        for (size_t i = 0; i < cost.size(); ++i)
            roots[i] = cost[i].second;
    }
    int nth = num_threads > 0 ? num_threads : (int) adacpp::effective_concurrency();
    if (nth > (int) roots.size())
        nth = std::max(1, (int) roots.size());
    const bool bake_forced = step_bake_instances_forced(); // mirror write_step_file_impl's mode
    std::vector<ParityFormat> ifc_lanes(nth), step_lanes(nth);
    std::atomic<size_t> next{0};
    std::atomic<long> solids_in{0};
    std::atomic<long> total_instances{0}; // every placed occurrence in the source (the parity baseline)
    auto worker = [&](int t) {
        adacpp::step::Resolver r(idx);
        r.copy_metadata_from(master);
        ParityFormat &LI = ifc_lanes[t];
        ParityFormat &LS = step_lanes[t];
        std::string sb; // per-solid throwaway (emitters write here; we only read their stats)
        int local = 0;
        for (;;) {
            size_t i = next.fetch_add(1, std::memory_order_relaxed);
            if (i >= roots.size())
                break;
            NgeomRoot root = r.resolve_root(roots[i]); // the shared parse — resolved ONCE, both formats
            solids_in.fetch_add(1, std::memory_order_relaxed);
            total_instances.fetch_add((long) (root.transforms.empty() ? 1 : root.transforms.size()),
                                      std::memory_order_relaxed);

            for (const auto &[why, lost] : master.lost_places(roots[i])) {
                LI.geom.count(why, lost);
                LS.geom.count(why, lost);
            }

            // ── IFC: geometry once + one proxy per instance (IfcMappedItem) ──
            sb.clear();
            BrepEmitter emi(17, nullptr, deflection, angular_deg);
            std::vector<long> proxies;
            if (long n = emit_solid_ifc(emi, sb, root, roots[i], (uint64_t) i, proxies, nullptr, LI))
                LI.geom.drop_reasons[IFC_PLACEMENT_REFUSED] += n;
            LI.instances += (long) proxies.size();
            LI.geom.add(emi.stats());

            // ── STEP: mirror write_step_file_impl — geometry once, instances = placements, or one
            // baked part per instance ──
            bool any_solid = false, any_surface = false;
            StepForms forms;
            const auto written = [&] {
                any_solid |= forms.solid;
                any_surface |= forms.surface;
            };
            if (!bake_forced) {
                sb.clear();
                StepBrepEmitter ems(13, nullptr, deflection, angular_deg);
                if (emit_solid_step(ems, sb, root, roots[i], nullptr, nullptr, forms)) {
                    written();
                    LS.instances += (long) std::max<size_t>(1, root.transforms.size());
                }
                LS.geom.add(ems.stats());
            } else {
                size_t ninst = root.transforms.empty() ? 1 : root.transforms.size();
                bool skipped = false;
                for (size_t k = 0; k < ninst; ++k) {
                    double tf[16];
                    const double *tfp = nullptr;
                    if (!root.transforms.empty()) {
                        const std::array<float, 16> &M = root.transforms[k];
                        tf[0] = M[0];
                        tf[1] = M[4];
                        tf[2] = M[8];
                        tf[3] = M[12];
                        tf[4] = M[1];
                        tf[5] = M[5];
                        tf[6] = M[9];
                        tf[7] = M[13];
                        tf[8] = M[2];
                        tf[9] = M[6];
                        tf[10] = M[10];
                        tf[11] = M[14];
                        tfp = tf;
                    }
                    sb.clear();
                    StepBrepEmitter ems(13, tfp, deflection, angular_deg);
                    if (emit_solid_step(ems, sb, root, roots[i], nullptr, nullptr, forms)) {
                        written();
                        ++LS.instances;
                        LS.geom.add(ems.stats());
                    } else if (!skipped) { // the reason once, however many placements the solid has
                        skipped = true;
                        LS.geom.add(ems.stats());
                    }
                }
            }
            LS.count_body(any_solid, any_surface);

            r.clear_geom_cache();
            if (++local % 128 == 0)
                adacpp::mem_trim();
        }
        // Read-side skips (zero-area `$`-surface faces) — informational, not a
        // faces_dropped leg: the face carries no geometry in the source.
        if (r.degenerate_faces_skipped_ > 0) {
            LI.geom.drop_reasons["face:degenerate-skipped(read)"] += r.degenerate_faces_skipped_;
            LS.geom.drop_reasons["face:degenerate-skipped(read)"] += r.degenerate_faces_skipped_;
        }
    };
    adacpp::run_workers(nth, next, worker);
    for (int t = 0; t < nth; ++t) {
        ifc_out.merge(ifc_lanes[t]);
        step_out.merge(step_lanes[t]);
    }
    solids_in_out = solids_in.load() - step_out.surfaces_only;
    total_instances_out = total_instances.load();
}

// ---------------------------------------------------------------------------------------------
// NGEOM-blob record streams -> STEP / IFC files (the ada-object-model export fast path).
//
// The Python side walks an assembly, serializes each object's solid_geom() to an NGEOM blob
// (adapy serialize_geometries — the same vocabulary tessellate_stream decodes), and hands the
// records to these writers one at a time. Records are consumed LAZILY from any Python iterable
// (list or generator), and each record is decoded + emitted + released before the next is pulled,
// so a 100k-solid model streams at bounded memory. This replaces the ~ms/face per-entity Python
// writers (ifcopenshell / ap242_stream) with the ~µs/face C++ emitters for models whose objects
// all serialize to NGEOM.
//
// Record shape (a tuple/sequence; trailing elements optional):
//   (name, blob [, color_rgba [, transforms [, paths]]])
//     name        str|None — product name; non-empty overrides the blob's root id
//     blob        bytes    — one NGEOM buffer (usually one root; all roots are emitted)
//     color_rgba  4 floats — presentation colour; alpha < 0 (or None) = no colour
//     transforms  list of 16-float column-major (glTF) world placements; None/[] = one identity
//     paths       per-instance assembly path: list of [(rep_id, name), ...] levels, parallel to
//                 transforms (one entry total when transforms is empty)
//     member      (IFC writer only) dict describing the product as a structural MEMBER -- see
//                 parse_member_record. When given and writable, the product is written as that
//                 member (IfcBeam / IfcPlate / ... with axis, profile, cuts, material, psets) and the
//                 blob is not used; else the blob is written as before.
struct NgeomEmitRecord {
    std::string name;
    nb::bytes blob;
    std::array<float, 4> color{0.f, 0.f, 0.f, -1.f}; // alpha<0 sentinel => no colour
    std::vector<std::array<float, 16>> transforms;
    std::vector<std::vector<std::pair<int, std::string>>> paths;
    nb::object member; // None unless the record carries a member description
};

static NgeomEmitRecord parse_ngeom_record(nb::handle item) {
    NgeomEmitRecord rec;
    nb::sequence seq = nb::cast<nb::sequence>(item);
    size_t n = nb::len(seq);
    if (n < 2)
        throw std::runtime_error("NGEOM record needs at least (name, blob)");
    if (!seq[0].is_none())
        rec.name = nb::cast<std::string>(seq[0]);
    rec.blob = seq[1].is_none() ? nb::bytes("", 0) : nb::cast<nb::bytes>(seq[1]);
    if (n > 2 && !seq[2].is_none())
        rec.color = nb::cast<std::array<float, 4>>(seq[2]);
    if (n > 3 && !seq[3].is_none())
        rec.transforms = nb::cast<std::vector<std::array<float, 16>>>(seq[3]);
    if (n > 4 && !seq[4].is_none())
        rec.paths = nb::cast<std::vector<std::vector<std::pair<int, std::string>>>>(seq[4]);
    rec.member = n > 5 ? nb::borrow<nb::object>(seq[5]) : nb::none();
    return rec;
}

// -- the member description (stream_ngeom_to_ifc's record element 6) -------------------------------
//
//   {"ifc_class": "IfcBeam", "guid": str, "name": str, "description": str|None,
//    "object_type": str|None, "placement": 16 floats, column-major world matrix,
//    "axis": ((x,y,z), (x,y,z)) | None,
//    "profile": {"kind": "curves"|"circle"|"circle_hollow", "name": str|None,
//                "outer": curve, "inners": [curve], "radius": f, "wall_thickness": f,
//                "properties": {set: {prop: value}}},
//    "extrusion": {"origin", "axis", "ref", "direction": 3 floats each, "depth": f},
//    "cuts": [{"origin", "normal"[, "xdir"]: 3 floats, "agreement": bool}],   innermost first
//    "material": {"name", "category"|None, "properties_name", "properties": [(name, value,
//                 ifc_type|None)]} | None,
//    "psets": {set: {prop: value}}, "color": 4 floats | None,
//    "openings": [{"name": str, "guid": str, "blob": NGEOM bytes, "placement": 16 floats}]}
//   An opening is a solid subtracted from the member that is not a half-space (a hole): written as
//   an IfcOpeningElement (its solid through the NGEOM emitter, placed by its own world matrix) +
//   IfcRelVoidsElement, as model writers state one.
//   curve  = {"kind": "polyline"|"indexed", "points": [(x,y[,z])], "segments": [("line"|"arc",
//             (1-based indices))] | None} -- the member scan's own curve form.
//   value  = str | float | int | bool | None | list of those; typed by kind (IFCTEXT / IFCREAL /
//            IFCINTEGER / IFCBOOLEAN) unless an ifc_type is given.
// Lengths in MODEL units (the file declares unit_scale).
namespace member_parse {
namespace me = adacpp::ifc_member_emit;

inline nb::object get(const nb::dict &d, const char *k) {
    return d.contains(k) ? nb::borrow<nb::object>(d[k]) : nb::none();
}
inline std::array<double, 3> v3(const nb::handle &h) {
    nb::sequence s = nb::cast<nb::sequence>(h);
    return {nb::cast<double>(s[0]), nb::cast<double>(s[1]), nb::cast<double>(s[2])};
}
inline std::string str_or(const nb::object &o, bool &has) {
    has = !o.is_none();
    return has ? nb::cast<std::string>(o) : std::string();
}
inline me::Value value(const nb::handle &h) {
    me::Value v;
    using K = me::Value::Kind;
    if (h.is_none()) {
        v.kind = K::None;
    } else if (nb::isinstance<nb::bool_>(h)) {
        v.kind = K::Bool;
        v.b = nb::cast<bool>(h);
    } else if (nb::isinstance<nb::int_>(h)) {
        v.kind = K::Int;
        v.i = nb::cast<long long>(h);
    } else if (nb::isinstance<nb::float_>(h)) {
        v.kind = K::Real;
        v.d = nb::cast<double>(h);
    } else if (nb::isinstance<nb::str>(h)) {
        v.kind = K::Text;
        v.s = nb::cast<std::string>(h);
    } else if (nb::isinstance<nb::list>(h) || nb::isinstance<nb::tuple>(h)) {
        v.kind = K::List;
        for (nb::handle e : nb::cast<nb::sequence>(h))
            v.items.push_back(value(e));
    } else if (nb::isinstance<nb::dict>(h)) {
        // A nested set of properties (written as an IfcComplexProperty).
        v.kind = K::Map;
        for (auto [k, x] : nb::cast<nb::dict>(h))
            v.fields.emplace_back(nb::cast<std::string>(nb::str(k)), value(x));
    } else {
        // numpy scalars and the like: a number if it converts to one, else its text.
        try {
            v.d = nb::cast<double>(h);
            v.kind = K::Real;
        } catch (...) {
            v.kind = K::Text;
            v.s = nb::cast<std::string>(nb::str(h));
        }
    }
    return v;
}
// An attribute value that may be an ENTITY (level 4): {"ifc_class": ..., "attributes": {...}} is an
// entity instance to write (attributes nested the same way), {"type": "IfcParameterValue", "value": x}
// a defined-type value for a select attribute, a list a list of such; anything else a plain value.
inline me::Value node(const nb::handle &h) {
    if (nb::isinstance<nb::dict>(h)) {
        nb::dict d = nb::cast<nb::dict>(h);
        if (d.contains("ifc_class")) {
            me::Value v;
            v.kind = me::Value::Kind::Entity;
            v.s = nb::cast<std::string>(d["ifc_class"]);
            if (d.contains("attributes") && !d["attributes"].is_none())
                for (auto [k, x] : nb::cast<nb::dict>(d["attributes"]))
                    v.fields.emplace_back(nb::cast<std::string>(k), node(x));
            return v;
        }
        if (d.contains("type") && d.contains("value") && nb::len(d) == 2) {
            me::Value v;
            v.kind = me::Value::Kind::Typed;
            v.s = nb::cast<std::string>(d["type"]);
            v.items.push_back(node(d["value"]));
            return v;
        }
    }
    if (nb::isinstance<nb::list>(h) || nb::isinstance<nb::tuple>(h)) {
        me::Value v;
        v.kind = me::Value::Kind::List;
        for (nb::handle e : nb::cast<nb::sequence>(h))
            v.items.push_back(node(e));
        return v;
    }
    return value(h);
}
inline me::PropSets sets(const nb::object &o) {
    me::PropSets out;
    if (o.is_none())
        return out;
    for (auto [k, props] : nb::cast<nb::dict>(o)) {
        me::PropSet ps;
        for (auto [pk, pv] : nb::cast<nb::dict>(props))
            ps.emplace_back(nb::cast<std::string>(pk), value(pv));
        out.emplace_back(nb::cast<std::string>(k), std::move(ps));
    }
    return out;
}
inline me::Curve curve(const nb::object &o) {
    me::Curve c;
    if (o.is_none())
        return c;
    nb::dict d = nb::cast<nb::dict>(o);
    c.kind = nb::cast<std::string>(d["kind"]);
    c.dim = 2;
    for (nb::handle p : nb::cast<nb::sequence>(d["points"])) {
        nb::sequence s = nb::cast<nb::sequence>(p);
        size_t n = nb::len(s);
        if (n > 2)
            c.dim = 3;
        c.points.push_back({nb::cast<double>(s[0]), nb::cast<double>(s[1]), n > 2 ? nb::cast<double>(s[2]) : 0.0});
    }
    nb::object segs = get(d, "segments");
    if (!segs.is_none()) {
        c.has_segments = true;
        for (nb::handle sh : nb::cast<nb::sequence>(segs)) {
            nb::sequence s = nb::cast<nb::sequence>(sh);
            std::vector<int> ix;
            for (nb::handle i : nb::cast<nb::sequence>(s[1]))
                ix.push_back(nb::cast<int>(i));
            c.segments.emplace_back(nb::cast<std::string>(s[0]) == "arc", std::move(ix));
        }
    }
    return c;
}
inline me::Profile profile(const nb::handle &h) {
    me::Profile p;
    nb::dict prof = nb::cast<nb::dict>(h);
    p.kind = nb::cast<std::string>(prof["kind"]);
    p.name = str_or(get(prof, "name"), p.has_name);
    p.outer = curve(get(prof, "outer"));
    nb::object inners = get(prof, "inners");
    if (!inners.is_none())
        for (nb::handle c : nb::cast<nb::sequence>(inners))
            p.inners.push_back(curve(nb::borrow<nb::object>(c)));
    if (nb::object r = get(prof, "radius"); !r.is_none())
        p.radius = nb::cast<double>(r);
    if (nb::object w = get(prof, "wall_thickness"); !w.is_none())
        p.wall_thickness = nb::cast<double>(w);
    p.properties = sets(get(prof, "properties"));
    if (nb::object k = get(prof, "key"); !k.is_none())
        p.key = nb::cast<std::string>(nb::str(k));
    if (nb::object c = get(prof, "ifc_class"); !c.is_none())
        p.ifc_class = nb::cast<std::string>(c);
    if (nb::object a = get(prof, "attributes"); !a.is_none())
        for (auto [k, v] : nb::cast<nb::dict>(a))
            p.attributes[nb::cast<std::string>(k)] = node(v);
    return p;
}
// The member's "material_profile": associate its material through an IfcMaterialProfileSetUsage.
inline void material_profile(me::Member &m, const nb::dict &d) {
    nb::object o = get(d, "material_profile");
    if (o.is_none())
        return;
    nb::dict md = nb::cast<nb::dict>(o);
    me::MaterialProfile &mp = m.material_profile;
    m.has_material_profile = true;
    mp.name = str_or(get(md, "name"), mp.has_name);
    mp.description = str_or(get(md, "description"), mp.has_description);
    mp.category = str_or(get(md, "category"), mp.has_category);
    mp.set_name = str_or(get(md, "set_name"), mp.has_set_name);
    mp.set_description = str_or(get(md, "set_description"), mp.has_set_description);
    if (nb::object p = get(md, "priority"); !p.is_none()) {
        mp.priority = nb::cast<long long>(p);
        mp.has_priority = true;
    }
    if (nb::object c = get(md, "cardinal_point"); !c.is_none())
        mp.cardinal_point = nb::cast<int>(c);
}
// A description whose body is a profile: an extrusion (member records), a sweep or a revolve.
inline bool has_body(const nb::dict &d) {
    return (d.contains("profile") && d.contains("extrusion")) || d.contains("sweep") || d.contains("revolve");
}
// Optional {"origin", "axis", "ref"} Position of a swept solid.
inline void position(me::Member &m, const nb::object &o) {
    if (o.is_none())
        return;
    nb::dict p = nb::cast<nb::dict>(o);
    m.ext_origin = v3(p["origin"]);
    m.ext_axis = v3(p["axis"]);
    m.ext_ref = v3(p["ref"]);
}
inline void body(me::Member &m, const nb::dict &d) {
    if (nb::object sw = get(d, "sweep"); !sw.is_none()) {
        nb::dict s = nb::cast<nb::dict>(sw);
        m.body = "sweep";
        m.profile = profile(s["profile"]);
        nb::object dx = nb::borrow<nb::object>(s["directrix"]);
        if (nb::isinstance<nb::dict>(dx) && nb::cast<nb::dict>(dx).contains("ifc_class")) {
            m.directrix_node = node(dx); // level 4: any curve entity (an alignment's IfcGradientCurve ...)
            m.has_directrix_node = true;
        } else {
            m.directrix = curve(dx);
        }
        m.fixed_reference = v3(s["fixed_reference"]);
        position(m, get(s, "position"));
        return;
    }
    if (nb::object rv = get(d, "revolve"); !rv.is_none()) {
        nb::dict r = nb::cast<nb::dict>(rv);
        m.body = "revolve";
        m.profile = profile(r["profile"]);
        nb::sequence ax = nb::cast<nb::sequence>(r["axis"]);
        m.rev_origin = v3(ax[0]);
        m.rev_dir = v3(ax[1]);
        m.angle = nb::cast<double>(r["angle"]);
        position(m, get(r, "position"));
        return;
    }
    m.profile = profile(d["profile"]);
    nb::dict ex = nb::cast<nb::dict>(d["extrusion"]);
    m.ext_origin = v3(ex["origin"]);
    m.ext_axis = v3(ex["axis"]);
    m.ext_ref = v3(ex["ref"]);
    m.ext_dir = v3(ex["direction"]);
    m.depth = nb::cast<double>(ex["depth"]);
    if (nb::object ep = get(ex, "end_profile"); !ep.is_none()) {
        m.end_profile = profile(ep);
        m.has_end_profile = true;
    }
}
inline me::Material material(const nb::handle &h) {
    me::Material mat;
    nb::dict md = nb::cast<nb::dict>(h);
    mat.name = nb::cast<std::string>(md["name"]);
    mat.category = str_or(get(md, "category"), mat.has_category);
    bool has = false;
    mat.properties_name = str_or(get(md, "properties_name"), has);
    mat.guid = str_or(get(md, "guid"), has);
    nb::object props = get(md, "properties");
    if (!props.is_none())
        for (nb::handle ph : nb::cast<nb::sequence>(props)) {
            nb::sequence p = nb::cast<nb::sequence>(ph);
            me::Value v = value(p[1]);
            if (nb::len(p) > 2 && !p[2].is_none())
                v.ifc_type = nb::cast<std::string>(p[2]);
            mat.properties.emplace_back(nb::cast<std::string>(p[0]), std::move(v));
        }
    return mat;
}
// 16 numbers, column-major; `what` names the placement in the error for a shorter one.
inline std::array<double, 16> placement(const nb::handle &h, const std::string &what) {
    std::array<double, 16> m{};
    std::size_t n = 0;
    for (nb::handle v : nb::cast<nb::sequence>(h))
        if (n < 16)
            m[n++] = nb::cast<double>(v);
    if (n != 16)
        throw std::invalid_argument(what + " has " + std::to_string(n) + " numbers, needs 16 (column-major 4x4)");
    return m;
}
inline me::Member member(const nb::handle &h) {
    me::Member m;
    nb::dict d = nb::cast<nb::dict>(h);
    m.ifc_class = nb::cast<std::string>(d["ifc_class"]);
    m.guid = nb::cast<std::string>(d["guid"]);
    m.name = nb::cast<std::string>(d["name"]);
    m.description = str_or(get(d, "description"), m.has_description);
    m.object_type = str_or(get(d, "object_type"), m.has_object_type);
    nb::object pl = get(d, "placement");
    if (!pl.is_none())
        m.placement = placement(pl, "the placement of member '" + m.guid + "'");
    nb::object axis = get(d, "axis");
    if (!axis.is_none()) {
        nb::sequence s = nb::cast<nb::sequence>(axis);
        m.axis_p1 = v3(s[0]);
        m.axis_p2 = v3(s[1]);
        m.has_axis = true;
    }
    body(m, d);
    nb::object cuts = get(d, "cuts");
    if (!cuts.is_none())
        for (nb::handle ch : nb::cast<nb::sequence>(cuts)) {
            nb::dict cd = nb::cast<nb::dict>(ch);
            me::Cut c;
            c.origin = v3(cd["origin"]);
            c.normal = v3(cd["normal"]);
            if (nb::object x = get(cd, "xdir"); !x.is_none()) {
                c.xdir = v3(x);
                c.has_xdir = true;
            }
            c.agreement = nb::cast<bool>(cd["agreement"]);
            m.cuts.push_back(c);
        }
    nb::object mat = get(d, "material");
    if (!mat.is_none()) {
        m.has_material = true;
        m.material = material(mat);
    }
    material_profile(m, d);
    m.psets = sets(get(d, "psets"));
    nb::object col = get(d, "color");
    if (!col.is_none()) {
        m.color = nb::cast<std::array<float, 4>>(col);
        m.has_color = true;
    }
    return m;
}
} // namespace member_parse

// -- the model description (stream_ngeom_to_ifc's `model`) and the generic product description -----
// The field reference is docs/ifc_writer_records.md.
namespace model_parse {
namespace pe = adacpp::ifc_product_emit;
namespace me = adacpp::ifc_member_emit;
using member_parse::get;
using member_parse::value;

inline std::string str(const nb::object &o) {
    return o.is_none() ? std::string() : nb::cast<std::string>(nb::str(o));
}
inline std::vector<std::string> strs(const nb::object &o) {
    std::vector<std::string> v;
    if (o.is_none())
        return v;
    if (nb::isinstance<nb::str>(o)) {
        v.push_back(nb::cast<std::string>(o));
        return v;
    }
    for (nb::handle h : nb::cast<nb::sequence>(o))
        v.push_back(nb::cast<std::string>(nb::str(h)));
    return v;
}
inline pe::Mat4 mat16(const nb::object &o) {
    pe::Mat4 m = pe::identity();
    size_t i = 0;
    for (nb::handle v : nb::cast<nb::sequence>(o))
        if (i < 16)
            m[i++] = nb::cast<double>(v);
    if (i != 16)
        throw nb::value_error("native IFC writer: a placement is 16 floats (column-major 4x4)");
    return m;
}
inline adacpp::ifc_member_emit::QuantitySets qsets(const nb::object &o) {
    adacpp::ifc_member_emit::QuantitySets out;
    if (o.is_none())
        return out;
    for (auto [k, qs] : nb::cast<nb::dict>(o)) {
        adacpp::ifc_member_emit::QuantitySet set;
        for (auto [qk, qv] : nb::cast<nb::dict>(qs)) {
            adacpp::ifc_member_emit::Quantity q;
            q.name = nb::cast<std::string>(nb::str(qk));
            if (nb::isinstance<nb::dict>(qv)) {
                nb::dict qd = nb::cast<nb::dict>(qv);
                q.kind = nb::cast<std::string>(qd["kind"]);
                q.value = nb::cast<double>(qd["value"]);
            } else {
                nb::sequence s = nb::cast<nb::sequence>(qv);
                q.kind = nb::cast<std::string>(s[0]);
                q.value = nb::cast<double>(s[1]);
            }
            set.push_back(q);
        }
        out.emplace_back(nb::cast<std::string>(nb::str(k)), std::move(set));
    }
    return out;
}
inline pe::Obj obj(const nb::handle &h, const char *default_class) {
    pe::Obj o;
    nb::dict d = nb::cast<nb::dict>(h);
    o.ifc_class = d.contains("ifc_class") && !d["ifc_class"].is_none() ? nb::cast<std::string>(d["ifc_class"])
                                                                       : std::string(default_class);
    o.guid = str(get(d, "guid"));
    nb::object nm = get(d, "name");
    o.has_name = !nm.is_none();
    o.name = str(nm);
    static const std::pair<const char *, const char *> shortcuts[] = {{"description", "Description"},
                                                                      {"object_type", "ObjectType"},
                                                                      {"tag", "Tag"},
                                                                      {"long_name", "LongName"},
                                                                      {"predefined_type", "PredefinedType"}};
    for (const auto &[key, attr] : shortcuts) {
        nb::object v = get(d, key);
        if (!v.is_none())
            o.soft[attr] = value(v);
    }
    if (nb::object a = get(d, "attributes"); !a.is_none())
        for (auto [k, v] : nb::cast<nb::dict>(a))
            o.attributes[nb::cast<std::string>(k)] = member_parse::node(v);
    // level 4: an IfcGrid's axes, {"u": [{"tag", "points"}], "v": [...], "w": [...]} -> UAxes / VAxes /
    // WAxes of IfcGridAxis(AxisTag, IfcPolyline(points), SameSense .T.).
    if (nb::object ga = get(d, "grid_axes"); !ga.is_none()) {
        nb::dict gd = nb::cast<nb::dict>(ga);
        auto num = [](double x) {
            me::Value v;
            v.kind = me::Value::Kind::Real;
            v.d = x;
            return v;
        };
        auto entity = [](const char *cls) {
            me::Value v;
            v.kind = me::Value::Kind::Entity;
            v.s = cls;
            return v;
        };
        auto list = []() {
            me::Value v;
            v.kind = me::Value::Kind::List;
            return v;
        };
        for (const auto &[key, attr] :
             {std::pair<const char *, const char *>{"u", "UAxes"}, {"v", "VAxes"}, {"w", "WAxes"}}) {
            nb::object axes = get(gd, key);
            if (axes.is_none())
                continue;
            me::Value lst = list();
            for (nb::handle ah : nb::cast<nb::sequence>(axes)) {
                nb::dict ad = nb::cast<nb::dict>(ah);
                me::Value pts = list();
                for (nb::handle ph : nb::cast<nb::sequence>(ad["points"])) {
                    nb::sequence ps = nb::cast<nb::sequence>(ph);
                    me::Value coords = list();
                    for (nb::handle c : ps)
                        coords.items.push_back(num(nb::cast<double>(c)));
                    me::Value pt = entity("IfcCartesianPoint");
                    pt.fields.emplace_back("Coordinates", coords);
                    pts.items.push_back(pt);
                }
                me::Value poly = entity("IfcPolyline");
                poly.fields.emplace_back("Points", pts);
                me::Value axis = entity("IfcGridAxis");
                if (nb::object tag = get(ad, "tag"); !tag.is_none())
                    axis.fields.emplace_back("AxisTag", value(tag));
                axis.fields.emplace_back("AxisCurve", poly);
                me::Value same;
                same.kind = me::Value::Kind::Bool;
                same.b = ad.contains("same_sense") ? nb::cast<bool>(ad["same_sense"]) : true;
                axis.fields.emplace_back("SameSense", same);
                lst.items.push_back(axis);
            }
            o.attributes[attr] = lst;
        }
    }
    if (nb::object pl = get(d, "placement"); !pl.is_none()) {
        o.placement = mat16(pl);
        o.has_placement = true;
    }
    o.parent = str(get(d, "parent"));
    o.psets = member_parse::sets(get(d, "psets"));
    o.qsets = qsets(get(d, "qsets"));
    if (nb::object ports = get(d, "ports"); !ports.is_none())
        for (nb::handle ph : nb::cast<nb::sequence>(ports))
            o.ports.push_back(obj(ph, "IfcDistributionPort"));
    return o;
}
inline std::vector<std::array<double, 3>> points(const nb::object &o) {
    std::vector<std::array<double, 3>> pts;
    if (o.is_none())
        return pts;
    for (nb::handle p : nb::cast<nb::sequence>(o))
        pts.push_back(member_parse::v3(p));
    return pts;
}
inline pe::Product product(const nb::handle &h) {
    pe::Product p;
    nb::dict d = nb::cast<nb::dict>(h);
    p.obj = obj(h, "IfcBuildingElementProxy");
    if (member_parse::has_body(d)) {
        p.has_member_body = true;
        member_parse::body(p.member, d);
        member_parse::material_profile(p.member, d);
        if (nb::object cuts = get(d, "cuts"); !cuts.is_none())
            for (nb::handle ch : nb::cast<nb::sequence>(cuts)) {
                nb::dict cd = nb::cast<nb::dict>(ch);
                adacpp::ifc_member_emit::Cut c;
                c.origin = member_parse::v3(cd["origin"]);
                c.normal = member_parse::v3(cd["normal"]);
                if (nb::object x = get(cd, "xdir"); !x.is_none()) {
                    c.xdir = member_parse::v3(x);
                    c.has_xdir = true;
                }
                c.agreement = nb::cast<bool>(cd["agreement"]);
                p.member.cuts.push_back(c);
            }
    } else if (nb::object cuts = get(d, "cuts"); !cuts.is_none()) {
        // level 4: half-space cuts of a body that is not a profile body (blob / items)
        for (nb::handle ch : nb::cast<nb::sequence>(cuts)) {
            nb::dict cd = nb::cast<nb::dict>(ch);
            adacpp::ifc_member_emit::Cut c;
            c.origin = member_parse::v3(cd["origin"]);
            c.normal = member_parse::v3(cd["normal"]);
            if (nb::object x = get(cd, "xdir"); !x.is_none()) {
                c.xdir = member_parse::v3(x);
                c.has_xdir = true;
            }
            c.agreement = nb::cast<bool>(cd["agreement"]);
            p.cuts.push_back(c);
        }
    }
    if (nb::object mat = get(d, "material"); !mat.is_none()) {
        p.has_material = true;
        p.material = member_parse::material(mat);
    }
    if (nb::object col = get(d, "color"); !col.is_none()) {
        p.color = nb::cast<std::array<float, 4>>(col);
        p.has_color = true;
    }
    if (nb::object ax = get(d, "axis"); !ax.is_none() && nb::isinstance<nb::dict>(ax)) {
        p.axis_node = member_parse::node(ax); // level 4: a curve entity (a trimmed circle ...)
        p.has_axis_node = true;
        if (p.has_member_body) {
            p.member.has_axis_node = true;
            p.member.axis_node = p.axis_node;
            p.member.has_axis = false;
        }
    } else {
        p.axis = points(ax);
    }
    if (nb::object its = get(d, "items"); !its.is_none())
        for (nb::handle ih : nb::cast<nb::sequence>(its)) {
            nb::dict id = nb::cast<nb::dict>(ih);
            pe::Item it;
            it.kind = nb::cast<std::string>(id["kind"]);
            if (nb::object en = get(id, "entity"); !en.is_none())
                it.entity = member_parse::node(en);
            if (nb::object rt = get(id, "rep_type"); !rt.is_none())
                it.rep_type = nb::cast<std::string>(rt);
            if (nb::object cv = get(id, "curve"); !cv.is_none())
                it.curve = member_parse::curve(cv);
            if (nb::object pos = get(id, "position"); !pos.is_none()) {
                nb::dict pd = nb::cast<nb::dict>(pos);
                if (nb::object v = get(pd, "origin"); !v.is_none())
                    it.origin = member_parse::v3(v);
                if (nb::object v = get(pd, "axis"); !v.is_none())
                    it.axis = member_parse::v3(v);
                if (nb::object v = get(pd, "ref"); !v.is_none())
                    it.ref = member_parse::v3(v);
            }
            for (const char *k : {"x_length", "y_length", "z_length", "height", "radius", "bottom_radius"})
                if (nb::object v = get(id, k); !v.is_none())
                    it.dims[k] = nb::cast<double>(v);
            it.coordinates = points(get(id, "coordinates"));
            if (nb::object fs = get(id, "faces"); !fs.is_none())
                for (nb::handle fh : nb::cast<nb::sequence>(fs))
                    it.faces.push_back(nb::cast<std::vector<int>>(fh));
            if (nb::object fs = get(id, "inner_faces"); !fs.is_none())
                for (nb::handle fh : nb::cast<nb::sequence>(fs))
                    it.inner_faces.push_back(fh.is_none() ? std::vector<std::vector<int>>{}
                                                          : nb::cast<std::vector<std::vector<int>>>(fh));
            if (nb::object c = get(id, "closed"); !c.is_none()) {
                it.closed = nb::cast<bool>(c);
                it.has_closed = true;
            }
            if (nb::object c = get(id, "color"); !c.is_none()) {
                it.color = nb::cast<std::array<float, 4>>(c);
                it.has_color = true;
            }
            p.items.push_back(std::move(it));
        }
    if (nb::object ms = get(d, "mapped_items"); !ms.is_none())
        for (nb::handle mh : nb::cast<nb::sequence>(ms)) {
            nb::dict md = nb::cast<nb::dict>(mh);
            pe::MappedItem mi;
            mi.source = nb::cast<std::string>(md["source"]);
            if (nb::object t = get(md, "transform"); !t.is_none())
                mi.transform = mat16(t);
            p.mapped.push_back(std::move(mi));
        }
    if (nb::object ops = get(d, "openings"); !ops.is_none())
        for (nb::handle oh : nb::cast<nb::sequence>(ops)) {
            pe::Opening op;
            op.obj = obj(oh, "IfcOpeningElement");
            nb::dict od = nb::cast<nb::dict>(oh);
            nb::bytes b = nb::cast<nb::bytes>(od["blob"]);
            op.blob.assign(b.c_str(), b.size());
            p.openings.push_back(std::move(op));
        }
    return p;
}
inline pe::Model model(const nb::handle &h) {
    pe::Model m;
    nb::dict d = nb::cast<nb::dict>(h);
    if (nb::object p = get(d, "project"); !p.is_none())
        m.project = obj(p, "IfcProject");
    else
        m.project.ifc_class = "IfcProject";
    if (nb::object oh = get(d, "owner_history"); !oh.is_none()) {
        nb::dict o = nb::cast<nb::dict>(oh);
        pe::OwnerHistory &h2 = m.owner_history;
        h2.present = true;
        if (nb::object p = get(o, "person"); !p.is_none()) {
            nb::dict pd = nb::cast<nb::dict>(p);
            h2.person_id = str(get(pd, "identification"));
            h2.family_name = str(get(pd, "family_name"));
            h2.given_name = str(get(pd, "given_name"));
            h2.middle_names = strs(get(pd, "middle_names"));
            h2.prefix_titles = strs(get(pd, "prefix_titles"));
            h2.suffix_titles = strs(get(pd, "suffix_titles"));
            h2.roles = strs(get(pd, "roles"));
        }
        if (nb::object org = get(o, "organization"); !org.is_none()) {
            nb::dict od = nb::cast<nb::dict>(org);
            h2.org_id = str(get(od, "identification"));
            h2.org_name = str(get(od, "name"));
            h2.org_description = str(get(od, "description"));
        }
        if (h2.org_name.empty())
            h2.org_name = "organization";
        if (nb::object app = get(o, "application"); !app.is_none()) {
            nb::dict ad = nb::cast<nb::dict>(app);
            if (nb::object v = get(ad, "version"); !v.is_none())
                h2.app_version = str(v);
            if (nb::object v = get(ad, "full_name"); !v.is_none())
                h2.app_full_name = str(v);
            if (nb::object v = get(ad, "identifier"); !v.is_none())
                h2.app_identifier = str(v);
        }
        if (nb::object v = get(o, "state"); !v.is_none())
            h2.state = str(v);
        h2.change_action = str(get(o, "change_action"));
        nb::object cd = get(o, "creation_date");
        h2.creation_date = cd.is_none() ? (long long) std::time(nullptr) : nb::cast<long long>(cd);
        if (nb::object v = get(o, "last_modified_date"); !v.is_none()) {
            h2.last_modified_date = nb::cast<long long>(v);
            h2.has_last_modified = true;
        }
    }
    if (nb::object f = get(d, "file"); !f.is_none()) {
        nb::dict fd = nb::cast<nb::dict>(f);
        m.file.name = str(get(fd, "name"));
        m.file.time_stamp = str(get(fd, "time_stamp"));
        m.file.author = strs(get(fd, "author"));
        m.file.organization = strs(get(fd, "organization"));
        if (nb::object v = get(fd, "preprocessor_version"); !v.is_none())
            m.file.preprocessor = str(v);
        if (nb::object v = get(fd, "originating_system"); !v.is_none())
            m.file.originating_system = str(v);
        m.file.authorization = str(get(fd, "authorization"));
        m.file.description = strs(get(fd, "description"));
    }
    if (nb::object s = get(d, "spatial"); !s.is_none())
        for (nb::handle x : nb::cast<nb::sequence>(s))
            m.spatial.push_back(obj(x, "IfcBuildingStorey"));
    if (nb::object g = get(d, "groups"); !g.is_none())
        for (nb::handle x : nb::cast<nb::sequence>(g)) {
            pe::Group gr;
            gr.obj = obj(x, "IfcGroup");
            nb::dict gd = nb::cast<nb::dict>(x);
            gr.members = strs(get(gd, "members"));
            gr.services = strs(get(gd, "services"));
            nb::object an = get(gd, "assign_name");
            gr.has_assign_name = !an.is_none();
            gr.assign_name = str(an);
            m.groups.push_back(std::move(gr));
        }
    if (nb::object t = get(d, "types"); !t.is_none())
        for (nb::handle x : nb::cast<nb::sequence>(t)) {
            pe::TypeObj ty;
            ty.obj = obj(x, "IfcBuildingElementProxyType");
            ty.objects = strs(get(nb::cast<nb::dict>(x), "objects"));
            m.types.push_back(std::move(ty));
        }
    if (nb::object ms = get(d, "materials"); !ms.is_none())
        for (nb::handle mh : nb::cast<nb::sequence>(ms))
            m.materials.push_back(member_parse::material(mh));
    if (nb::object r = get(d, "relations"); !r.is_none())
        for (nb::handle x : nb::cast<nb::sequence>(r)) {
            nb::dict rd = nb::cast<nb::dict>(x);
            pe::Relation rel;
            rel.ifc_class = nb::cast<std::string>(rd["ifc_class"]);
            rel.guid = str(get(rd, "guid"));
            nb::object n = get(rd, "name");
            rel.has_name = !n.is_none();
            rel.name = str(n);
            nb::object ds = get(rd, "description");
            rel.has_description = !ds.is_none();
            rel.description = str(ds);
            if (nb::object a = get(rd, "attributes"); !a.is_none())
                for (auto [k, v] : nb::cast<nb::dict>(a))
                    rel.attributes[nb::cast<std::string>(k)] = member_parse::node(v);
            m.relations.push_back(std::move(rel));
        }
    return m;
}
} // namespace model_parse

// Attach a record's out-of-band metadata to a decoded root (the blob carries geometry + id only).
// Template so both record forms share it: NgeomEmitRecord (Python-owned blob, the serial STEP/IFC
// emitters) and NgeomTessRecord (GIL-free copy, the threaded GLB/mesh tessellation path below).
template <class Rec> static void apply_record_meta(adacpp::ngeom::NgeomRoot &root, const Rec &rec) {
    if (!rec.name.empty())
        root.id = rec.name;
    if (rec.color[3] >= 0.0f) {
        root.has_color = true;
        root.cr = rec.color[0];
        root.cg = rec.color[1];
        root.cb = rec.color[2];
        root.ca = rec.color[3];
    }
    root.transforms = rec.transforms;
    root.instance_paths = rec.paths;
}

// NGEOM records -> AP242 STEP file. Serial (one running id, no renumber pass): decode each blob,
// emit each root via emit_solid_step — mapped-eligible multi-instance solids as ONE shared
// prototype + per-placement NAUO/CDSR references (write_step_file_impl's pattern), everything else
// baked per instance — then the NAUO assembly tree from the record paths, the mapped-instance root
// block (SPF statement order is irrelevant, so it can trail its references), and the colour trailer.
struct NgeomToStepStats : adacpp::ifc_emit::FileStats, StepFormCounts {};
static NgeomToStepStats stream_ngeom_to_step_impl(nb::iterable records, const std::string &out_path, double unit_scale,
                                                  double deflection, double angular_deg, bool native_solids) {
    using adacpp::ngeom::NgeomRoot;
    using adacpp::step_emit::StepBrepEmitter;
    NgeomToStepStats fs;
    fs.unit_scale = unit_scale;
    std::FILE *fp = std::fopen(out_path.c_str(), "wb");
    if (!fp)
        return fs;
    std::string hdr = step_header_block(unit_scale);
    std::fwrite(hdr.data(), 1, hdr.size(), fp);
    // Reserve the mapped-instance shared-root ids up front (#14..#17 root PRODUCT chain, #18 world
    // rep — written at the end, only if some solid actually took the mapped path; unused reserved
    // ids are legal SPF gaps and keep this writer renumber-free).
    const long K = step_header_last_id(unit_scale, true);
    const long ROOT_PD = 16, WORLD_REP = 18, IDENTITY_AXIS = 13;
    long nid = K;
    std::string buf;
    buf.reserve(1 << 22);
    auto flush = [&](bool force) {
        if (buf.size() >= (4u << 20) || force) {
            std::fwrite(buf.data(), 1, buf.size(), fp);
            buf.clear();
        }
    };
    const bool bake_forced = step_bake_instances_forced();
    StepAssemblyLeaves leaves;    // baked leaves (mapped leaves hang under ROOT_PD instead)
    std::vector<long> styled;     // STYLED_ITEM ids for the presentation trailer
    std::vector<long> world_axes; // mapped-instance AXIS2 ids -> the world rep's items
    long sid = 0;
    for (nb::handle item : records) {
        NgeomEmitRecord rec = parse_ngeom_record(item);
        adacpp::ngeom::NgeomDoc doc =
            adacpp::ngeom::decode(reinterpret_cast<const uint8_t *>(rec.blob.c_str()), rec.blob.size());
        for (NgeomRoot &root : doc.roots) {
            ++sid;
            ++fs.solids_in;
            apply_record_meta(root, rec);
            std::string nm = root.id.empty() ? ("solid_" + std::to_string(sid)) : adacpp::spf::text(root.id);
            bool any = false;
            StepForms forms;
            forms.native_solids = native_solids;
            StepFormOfSolid form;
            if (!bake_forced && step_mapped_eligible(root)) {
                StepBrepEmitter em(nid, nullptr, deflection, angular_deg);
                long rep_id = 0;
                std::vector<long> solid_ids;
                long pd = emit_solid_step(em, buf, root, sid, &rep_id, &solid_ids, forms);
                if (pd) {
                    emit_step_mapped_instances(em, buf, rep_id, pd, nm, sid, root.transforms, ROOT_PD, WORLD_REP,
                                               IDENTITY_AXIS, world_axes);
                    if (root.has_color)
                        for (const long id : solid_ids)
                            styled.push_back(emit_step_color(em, buf, id, root.cr, root.cg, root.cb));
                    nid = em.current_id();
                    any = true;
                    fs.instances_out += (long) root.transforms.size();
                }
                fs.geom.add(em.stats()); // also of a solid that isn't written: it has the reason
            } else {
                size_t ninst = root.transforms.empty() ? 1 : root.transforms.size();
                bool skipped = false;
                for (size_t k = 0; k < ninst; ++k) {
                    double tf[16];
                    const double *tfp = nullptr;
                    if (!root.transforms.empty()) {
                        // ng:: transforms are column-major glTF; StepBrepEmitter wants row-major.
                        const std::array<float, 16> &M = root.transforms[k];
                        tf[0] = M[0];
                        tf[1] = M[4];
                        tf[2] = M[8];
                        tf[3] = M[12];
                        tf[4] = M[1];
                        tf[5] = M[5];
                        tf[6] = M[9];
                        tf[7] = M[13];
                        tf[8] = M[2];
                        tf[9] = M[6];
                        tf[10] = M[10];
                        tf[11] = M[14];
                        tfp = tf;
                    }
                    StepBrepEmitter em(nid, tfp, deflection, angular_deg);
                    long rep_id = 0;
                    std::vector<long> solid_ids;
                    bool brep = true;
                    long pd = emit_solid_step(em, buf, root, sid, &rep_id, &solid_ids, forms, &brep);
                    if (pd) {
                        form.placed(brep, forms.why);
                        if (root.has_color)
                            for (const long id : solid_ids)
                                styled.push_back(emit_step_color(em, buf, id, root.cr, root.cg, root.cb));
                        nid = em.current_id();
                        any = true;
                        ++fs.instances_out;
                        leaves.add(pd, rep_id, k < root.instance_paths.size() ? &root.instance_paths[k] : nullptr);
                        fs.geom.add(em.stats());
                    } else if (!skipped) { // the reason once, however many placements the solid has
                        skipped = true;
                        fs.geom.add(em.stats());
                    }
                }
            }
            form.count(root, fs);
            if (any)
                ++fs.solids_out;
            else
                ++fs.products_skipped;
            flush(false);
        }
    }
    fs.products_total = fs.solids_in;
    StepBrepEmitter emtail(nid, nullptr, deflection, angular_deg);
    emit_step_assembly_tree(emtail, buf, leaves, [&] { flush(false); });
    if (!world_axes.empty()) {
        buf += "#14=PRODUCT('model','model','',(#3));\n";
        buf += "#15=PRODUCT_DEFINITION_FORMATION('','',#14);\n";
        buf += "#16=PRODUCT_DEFINITION('design','',#15,#4);\n";
        buf += "#17=PRODUCT_DEFINITION_SHAPE('','',#16);\n";
        buf += "#18=SHAPE_REPRESENTATION('model',(#13";
        for (long a : world_axes) {
            buf += ",#";
            buf += std::to_string(a);
        }
        buf += "),#9);\n";
        emtail.emit_entity(buf, "SHAPE_DEFINITION_REPRESENTATION(#17,#18)");
    }
    step_color_trailer(emtail, buf, styled);
    buf += "ENDSEC;\nEND-ISO-10303-21;\n";
    flush(true);
    std::fclose(fp);
    return fs;
}

// A member's openings (member description "openings"): each solid is emitted by the NGEOM emitter
// as the body of an IfcOpeningElement placed by its own world matrix, voiding `host`. An opening
// whose solid does not emit, or whose placement no IFC transform holds, is dropped. Returns how many are.
static int emit_member_openings(adacpp::ifc_emit::BrepEmitter &em, adacpp::ifc_member_emit::MemberWriter &members,
                                std::string &buf, long host, const nb::object &member, uint64_t guid_solid) {
    using namespace adacpp::ifc_emit;
    nb::dict d = nb::cast<nb::dict>(member);
    if (!d.contains("openings") || d["openings"].is_none())
        return 0;
    int dropped = 0;
    uint64_t k = 0;
    long index = -1;
    for (nb::handle oh : nb::cast<nb::sequence>(d["openings"])) {
        ++dropped; // until it is written
        ++index;
        nb::dict od = nb::cast<nb::dict>(oh);
        nb::bytes blob = nb::cast<nb::bytes>(od["blob"]);
        adacpp::ngeom::NgeomDoc doc =
            adacpp::ngeom::decode(reinterpret_cast<const uint8_t *>(blob.c_str()), blob.size());
        if (doc.roots.empty())
            continue;
        std::array<double, 16> M{1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1};
        if (od.contains("placement") && !od["placement"].is_none())
            M = member_parse::placement(od["placement"], "the placement of opening " + std::to_string(index) +
                                                             " of member '" + nb::cast<std::string>(d["guid"]) + "'");
        const adacpp::ifc_transform::Split place = adacpp::ifc_transform::split(M);
        if (!place.holds_body())
            continue;
        M = place.rigid;
        std::string rep_type;
        long solid = em.emit_solid(buf, doc.roots[0], rep_type);
        if (!solid)
            continue;
        namespace me = adacpp::ifc_member_emit;
        auto R = [](double v) { return me::real(v); };
        auto pt = [&](double x, double y, double z) {
            return em.emit_entity(buf, "IFCCARTESIANPOINT((" + R(x) + "," + R(y) + "," + R(z) + "))");
        };
        auto dr = [&](double x, double y, double z) {
            return em.emit_entity(buf, "IFCDIRECTION((" + R(x) + "," + R(y) + "," + R(z) + "))");
        };
        long loc = pt(M[12], M[13], M[14]), az = dr(M[8], M[9], M[10]), ax = dr(M[0], M[1], M[2]);
        long a2 = em.emit_entity(buf, "IFCAXIS2PLACEMENT3D(#" + std::to_string(loc) + ",#" + std::to_string(az) + ",#" +
                                          std::to_string(ax) + ")");
        long lp = em.emit_entity(buf, "IFCLOCALPLACEMENT(#11,#" + std::to_string(a2) + ")");
        long sr = em.emit_entity(buf, "IFCSHAPEREPRESENTATION(#6,'Body','" + rep_type + "',(#" + std::to_string(solid) +
                                          "))");
        if (place.fit == adacpp::ifc_transform::Fit::Scaled)
            sr = members.mapped_rep(buf, 6, "Body", sr, place.rest);
        long pds = em.emit_entity(buf, "IFCPRODUCTDEFINITIONSHAPE($,$,(#" + std::to_string(sr) + "))");
        const std::string guid =
            od.contains("guid") ? nb::cast<std::string>(od["guid"]) : ifc_guid(guid_number(guid_solid, k));
        const std::string name = od.contains("name") ? nb::cast<std::string>(od["name"]) : std::string("opening");
        long op = em.emit_entity(buf, "IFCOPENINGELEMENT('" + me::text(guid) + "',$,'" + me::text(name) + "',$,$,#" +
                                          std::to_string(lp) + ",#" + std::to_string(pds) + ",$,.OPENING.)");
        em.emit_entity(buf, "IFCRELVOIDSELEMENT('" +
                                ifc_guid(guid_number(guid_solid, k, GUID_OPENING_RELS, GUID_MEMBER_RELS)) +
                                "',$,$,$,#" + std::to_string(host) + ",#" + std::to_string(op) + ")");
        --dropped;
        ++k;
    }
    return dropped;
}

// NGEOM records -> IFC file. The record-stream sibling of blobs_to_ifc_impl (which takes parallel
// lists): same emit_solid_ifc + IfcStyledItem + spatial tree, but records are pulled lazily so a
// generator streams at bounded memory.
static adacpp::ifc_emit::FileStats stream_ngeom_to_ifc_impl(nb::iterable records, const std::string &out_path,
                                                            const std::string &schema, double unit_scale,
                                                            double deflection, double angular_deg) {
    using namespace adacpp::ifc_emit;
    using adacpp::ngeom::NgeomRoot;
    FileStats fs;
    fs.unit_scale = unit_scale;
    std::FILE *fp = std::fopen(out_path.c_str(), "wb");
    if (!fp)
        return fs;
    const adacpp::OutputFileGuard fp_guard(fp, out_path); // when an error leaves here
    std::string buf;
    buf.reserve(1 << 22);
    auto flush = [&](bool force) {
        if (buf.size() >= (4u << 20) || force) {
            std::fwrite(buf.data(), 1, buf.size(), fp);
            buf.clear();
        }
    };
    buf += ifc_header_block(schema, unit_scale);
    BrepEmitter em(100, nullptr, deflection, angular_deg);
    std::vector<long> proxies;
    std::vector<IfcPath> proxy_paths;
    // Members (records with a member description) share the emitter's id counter; their own
    // relationship guids live in a namespace disjoint from the proxies' and the spatial tree's.
    adacpp::ifc_member_emit::MemberWriter members([&]() { return em.alloc_id(); },
                                                  [](uint64_t n) { return ifc_guid(GUID_MEMBER_RELS + n); }, 6, 11);
    const bool ifc4x3 = schema.rfind("IFC4X3", 0) == 0;
    em.set_ifc4x3(ifc4x3);
    members.set_ifc4x3(ifc4x3);
    long sid = 0, refused = 0;
    for (nb::handle item : records) {
        NgeomEmitRecord rec = parse_ngeom_record(item);
        if (!rec.member.is_none()) {
            if (!member_parse::has_body(nb::cast<nb::dict>(rec.member)))
                throw nb::value_error("stream_ngeom_to_ifc: a product description without a profile body is written "
                                      "only with model= (see ifc_writer_records_version)");
            adacpp::ifc_member_emit::Member m = member_parse::member(rec.member);
            if (m.name.empty())
                m.name = rec.name;
            if (!m.has_color && rec.color[3] >= 0.0f) {
                m.color = rec.color;
                m.has_color = true;
            }
            ++sid;
            ++fs.solids_in;
            long product = members.emit(buf, m);
            if (product) {
                ++fs.solids_out;
                ++fs.instances_out;
                proxies.push_back(product);
                proxy_paths.push_back(rec.paths.empty() ? IfcPath{} : rec.paths[0]);
                if (emit_member_openings(em, members, buf, product, rec.member, (uint64_t) sid))
                    ++fs.products_skipped; // written, but not with every opening
                flush(false);
                continue;
            }
            --sid;
            --fs.solids_in; // not writable as a member: written from its blob below, counted there
            if (rec.blob.size() == 0) {
                ++fs.solids_in;
                ++fs.products_skipped; // and no blob to fall back on: counted, never silent
                continue;
            }
        }
        adacpp::ngeom::NgeomDoc doc =
            adacpp::ngeom::decode(reinterpret_cast<const uint8_t *>(rec.blob.c_str()), rec.blob.size());
        for (NgeomRoot &root : doc.roots) {
            ++sid;
            ++fs.solids_in;
            apply_record_meta(root, rec);
            size_t before = proxies.size();
            const long n = emit_solid_ifc(em, buf, root, sid, (uint64_t) sid, proxies, &proxy_paths, fs);
            refused += n;
            if (proxies.size() == before || n)
                ++fs.products_skipped; // not written, or not in every place
            fs.instances_out += (long) (proxies.size() - before);
            flush(false);
        }
    }
    fs.products_total = fs.solids_in;
    members.finish(buf);
    emit_spatial_tree(buf, [&]() { return em.alloc_id(); }, proxies, proxy_paths);
    buf += "ENDSEC;\nEND-ISO-10303-21;\n";
    flush(true);
    std::fclose(fp);
    fp = nullptr;
    fs.geom = em.stats();
    if (refused)
        fs.geom.drop_reasons[IFC_PLACEMENT_REFUSED] += refused;
    return fs;
}

// NGEOM records + a MODEL description -> IFC file: the full writer (ifc_product_emit.h). Project,
// owner history, units and contexts first, then the containers, then each record as the product it
// describes (record element 6: any class, the caller's GUID, material, property/quantity sets,
// openings, ports; body from the blob or a profile), and finally everything that refers across
// products (containment, materials, groups, types, relations). Records without a description are
// written as IfcBuildingElementProxy. What cannot be written is returned in `issues`.
static adacpp::ifc_emit::FileStats
stream_ngeom_to_ifc_model_impl(nb::iterable records, const std::string &out_path, const std::string &schema,
                               double unit_scale, double deflection, double angular_deg, const nb::handle &model_obj,
                               std::vector<adacpp::ifc_product_emit::Issue> &issues) {
    using namespace adacpp::ifc_emit;
    namespace pe = adacpp::ifc_product_emit;
    FileStats fs;
    fs.unit_scale = unit_scale;
    pe::ModelWriter W(schema, unit_scale, model_parse::model(model_obj));
    std::FILE *fp = std::fopen(out_path.c_str(), "wb");
    if (!fp)
        throw std::runtime_error("stream_ngeom_to_ifc: cannot open '" + out_path + "' for writing");
    const adacpp::OutputFileGuard fp_guard(fp, out_path); // when an error leaves here
    std::string buf;
    buf.reserve(1 << 22);
    auto flush = [&](bool force) {
        if (buf.size() >= (4u << 20) || force) {
            std::fwrite(buf.data(), 1, buf.size(), fp);
            buf.clear();
        }
    };
    const long last = W.write_header(buf);
    BrepEmitter em(last, nullptr, deflection, angular_deg);
    em.set_ifc4x3(W.ifc4x3());
    adacpp::ifc_member_emit::MemberWriter mw([&]() { return em.alloc_id(); }, [&](uint64_t) { return W.next_guid(); },
                                             W.body_context(), 0);
    W.begin(buf, mw);
    for (nb::handle item : records) {
        NgeomEmitRecord rec = parse_ngeom_record(item);
        std::vector<adacpp::ngeom::NgeomRoot> roots;
        if (rec.blob.size() > 0) {
            adacpp::ngeom::NgeomDoc doc =
                adacpp::ngeom::decode(reinterpret_cast<const uint8_t *>(rec.blob.c_str()), rec.blob.size());
            roots = std::move(doc.roots);
            for (NgeomRoot &root : roots)
                apply_record_meta(root, rec);
        }
        ++fs.solids_in;
        const size_t before = W.issues().size();
        if (!rec.member.is_none()) {
            pe::Product p = model_parse::product(rec.member);
            if (p.obj.name.empty() && !p.obj.has_name)
                p.obj.name = rec.name;
            if (!p.has_color && rec.color[3] >= 0.0f) {
                p.color = rec.color;
                p.has_color = true;
            }
            if (!p.has_member_body && roots.empty() && rec.blob.size() > 0)
                W.issues().push_back({p.obj.name, p.obj.guid, "its NGEOM blob holds no solid"});
            W.product(buf, em, std::move(p), roots, rec.transforms,
                      rec.paths.empty() ? std::vector<std::pair<int, std::string>>{} : rec.paths[0]);
        } else if (roots.empty()) {
            W.issues().push_back({rec.name, "", "no product description and no solid in its blob"});
        } else {
            W.anonymous(buf, em, rec.name, roots, rec.transforms, rec.paths);
        }
        if (W.issues().size() > before)
            ++fs.products_skipped;
        else
            ++fs.solids_out;
        ++fs.instances_out;
        flush(false);
    }
    fs.products_total = fs.solids_in;
    W.finish(buf);
    buf += "ENDSEC;\nEND-ISO-10303-21;\n";
    flush(true);
    std::fclose(fp);
    fp = nullptr;
    fs.geom = em.stats();
    issues = W.issues();
    return fs;
}

// Report what a writer could not write: raise (strict) or warn -- never drop it silently.
static void report_ifc_issues(nb::dict &stats, const std::vector<adacpp::ifc_product_emit::Issue> &issues,
                              long legacy_skipped, bool strict) {
    nb::list lst;
    for (const auto &is : issues) {
        nb::dict d;
        d["name"] = is.name;
        d["guid"] = is.guid;
        d["reason"] = is.reason;
        lst.append(d);
    }
    stats["skipped"] = lst;
    const size_t n = issues.size() + (size_t) std::max(0L, legacy_skipped);
    if (n == 0)
        return;
    std::string msg = "stream_ngeom_to_ifc: " + std::to_string(n) + " product(s) not (fully) written";
    for (size_t i = 0; i < issues.size() && i < 5; ++i)
        msg += (i ? "; " : ": ") + (issues[i].name.empty() ? issues[i].guid : issues[i].name) + " (" +
               issues[i].reason + ")";
    if (issues.size() > 5)
        msg += "; ...";
    if (legacy_skipped > 0 && issues.empty())
        msg += " (no IFC form for their solid; see the audit's drop_reasons)";
    if (strict)
        throw std::runtime_error(msg);
    if (PyErr_WarnEx(PyExc_RuntimeWarning, msg.c_str(), 1) < 0)
        throw nb::python_error();
}

// ---------------------------------------------------------------------------------------------
// NGEOM-record streams -> GLB / OBJ / STL (the ada-object-model MESH export fast path).
//
// The same record front-end as stream_ngeom_to_step/ifc — (name, blob[, color[, transforms[,
// paths]]]) records pulled lazily from any Python iterable — feeding the back half of the native
// STEP->GLB / STEP->mesh cores: the libtess2/cdt tessellation tracks, world-transform + unit
// baking, the merge-by-colour GLB writer with inline EXT_meshopt, and the welded-OBJ / binary-STL
// lane writers. This replaces adapy's Python tessellation-scene assembly + trimesh writers for
// ada-object sources (Genie XML): a large model's 137 s xml->obj becomes the same class as the native
// step->obj leg.
//
// Parallel but DETERMINISTIC: the calling thread parses records (it holds the GIL) into a bounded
// task queue; `num_threads` pure-C++ workers decode + tessellate; each finished record is
// committed strictly in record order into ONE writer lane (a commit turnstile — the worker owning
// the next sequence number commits, others wait). Output bytes therefore depend only on the
// records and the tessellation knobs — never on scheduling or thread count — and a generator
// input is byte-identical to a list input. Backpressure is structural: at most `qcap` parsed
// records + one finished mesh per worker are in flight.

struct NgeomTessRecord { // GIL-free copy of one parsed record (workers never touch Python)
    std::string name;
    std::string blob;
    std::array<float, 4> color{0.f, 0.f, 0.f, -1.f};
    std::vector<std::array<float, 16>> transforms;
    std::vector<std::vector<std::pair<int, std::string>>> paths;
};

static NgeomTessRecord own_ngeom_record(nb::handle item) {
    NgeomEmitRecord r = parse_ngeom_record(item);
    NgeomTessRecord rec;
    rec.name = std::move(r.name);
    rec.blob.assign(r.blob.c_str(), r.blob.size());
    rec.color = r.color;
    rec.transforms = std::move(r.transforms);
    rec.paths = std::move(r.paths);
    return rec;
}

struct NgeomTessStats {
    long solids_in = 0, solids_out = 0, solids_skipped = 0, instances_out = 0;
    unsigned long long triangles = 0; // world triangles (per-solid tris x instances)
};

// Decode + tessellate one record into commit-ready GlbSolids: metadata attached, positions and
// instance translations pre-scaled to metres, per-face colours split into per-colour parts when
// requested (`split_by_face_colour`, the GLB material path; picking face ranges stay off). Pure
// C++ — runs on any thread.
static void ngeom_tess_process(const NgeomTessRecord &rec, const adacpp::ngeom::TessParams &tp, double unit_scale,
                               bool split_by_face_colour, std::vector<adacpp::glb::GlbSolid> &parts,
                               NgeomTessStats &st) {
    using adacpp::glb::GlbSolid;
    using adacpp::ngeom::NgeomDoc;
    using adacpp::ngeom::NgeomRoot;
    using adacpp::ngeom::TessMesh;
    NgeomDoc doc = adacpp::ngeom::decode(reinterpret_cast<const uint8_t *>(rec.blob.data()), rec.blob.size());
    for (NgeomRoot &root : doc.roots) {
        ++st.solids_in;
        apply_record_meta(root, rec);
        NgeomDoc one;
        one.roots.push_back(std::move(root));
        TessMesh tm = tessellate_doc(one, tp);
        // GlbSolid is triangles only: a curve-only body (CURVE_SET -> GL_LINES index pairs) would be
        // written as triangles over its line indices. Skip it, counted, so the caller falls back.
        if (tm.indices.empty() || tm.mesh_type == MeshType::LINES) {
            ++st.solids_skipped;
            continue;
        }
        const NgeomRoot &rr = one.roots[0];
        GlbSolid gs;
        gs.positions = std::move(tm.positions);
        gs.indices = std::move(tm.indices);
        gs.face_ranges.reserve(tm.face_ranges.size());
        for (const auto &fr : tm.face_ranges)
            gs.face_ranges.push_back(
                {fr.first_index, fr.index_count, fr.face_id, fr.face_seq, fr.has_color, fr.cr, fr.cg, fr.cb, fr.ca});
        gs.color = {rr.cr, rr.cg, rr.cb, rr.ca}; // grey default when !has_color
        gs.transforms = rr.transforms;
        gs.id = rr.id.empty() ? rec.name : rr.id;
        if (!rr.instance_paths.empty() && !rr.instance_paths[0].empty())
            gs.product_name = rr.instance_paths[0].back().second;
        gs.instance_paths = rr.instance_paths;
        if (unit_scale != 1.0) { // model units -> metres (positions + instance translations)
            const float s = (float) unit_scale;
            for (float &p : gs.positions)
                p *= s;
            for (auto &M : gs.transforms) {
                M[12] *= s;
                M[13] *= s;
                M[14] *= s;
            }
        }
        const size_t ninst = gs.transforms.empty() ? 1 : gs.transforms.size();
        ++st.solids_out;
        st.instances_out += (long) ninst;
        st.triangles += (unsigned long long) (gs.indices.size() / 3) * ninst;
        if (split_by_face_colour) {
            for (GlbSolid &part : adacpp::glb::split_solid_by_face_colour(gs)) {
                part.face_ranges.clear(); // colour split done; picking extras not exposed on this path
                parts.push_back(std::move(part));
            }
        } else {
            parts.push_back(std::move(gs));
        }
    }
}

// Pump records through `nthreads` tessellation workers, committing each record's parts in record
// order via `commit` (invoked by exactly one thread at a time). Python is touched only on the
// calling thread. The first worker/commit error is re-thrown after every thread has joined (the
// remaining queue still drains so the turnstile never deadlocks).
static NgeomTessStats stream_ngeom_tess_pump(nb::iterable records, const adacpp::ngeom::TessParams &tp, int nthreads,
                                             double unit_scale, bool split_by_face_colour,
                                             const std::function<void(std::vector<adacpp::glb::GlbSolid> &)> &commit) {
    NgeomTessStats total;
    if (nthreads <= 1) { // serial — also the no-pthreads (wasm) path
        for (nb::handle item : records) {
            NgeomTessRecord rec = own_ngeom_record(item);
            std::vector<adacpp::glb::GlbSolid> parts;
            ngeom_tess_process(rec, tp, unit_scale, split_by_face_colour, parts, total);
            commit(parts);
        }
        return total;
    }

    struct Task {
        size_t seq = 0;
        NgeomTessRecord rec;
    };
    std::mutex qm; // task queue (bounded)
    std::condition_variable q_can_push, q_can_pop;
    std::deque<Task> queue;
    bool input_done = false;
    const size_t qcap = (size_t) nthreads * 2 + 2;

    std::mutex cm; // commit turnstile: strictly-ordered single-writer commits
    std::condition_variable ccv;
    size_t next_commit = 0;

    std::mutex em;
    std::string error; // first failure (workers keep draining so the turnstile stays live)

    auto worker = [&]() {
        int local = 0;
        for (;;) {
            Task task;
            {
                std::unique_lock<std::mutex> lk(qm);
                q_can_pop.wait(lk, [&] { return !queue.empty() || input_done; });
                if (queue.empty())
                    return;
                task = std::move(queue.front());
                queue.pop_front();
            }
            q_can_push.notify_one();
            std::vector<adacpp::glb::GlbSolid> parts;
            NgeomTessStats st;
            try {
                ngeom_tess_process(task.rec, tp, unit_scale, split_by_face_colour, parts, st);
            } catch (const std::exception &ex) {
                std::lock_guard<std::mutex> lk(em);
                if (error.empty())
                    error = std::string(ex.what()) + " (record '" + task.rec.name + "')";
                parts.clear();
            }
            {
                std::unique_lock<std::mutex> lk(cm);
                ccv.wait(lk, [&] { return next_commit == task.seq; });
                try {
                    commit(parts);
                } catch (const std::exception &ex) {
                    std::lock_guard<std::mutex> elk(em);
                    if (error.empty())
                        error = std::string("commit: ") + ex.what();
                }
                total.solids_in += st.solids_in;
                total.solids_out += st.solids_out;
                total.solids_skipped += st.solids_skipped;
                total.instances_out += st.instances_out;
                total.triangles += st.triangles;
                ++next_commit;
            }
            ccv.notify_all();
            if (++local % 64 == 0)
                adacpp::mem_trim(); // return per-record churn to the OS
        }
    };

    std::vector<std::thread> pool;
    pool.reserve(nthreads);
    for (int t = 0; t < nthreads; ++t)
        pool.emplace_back(worker);
    auto finish = [&] {
        {
            std::lock_guard<std::mutex> lk(qm);
            input_done = true;
        }
        q_can_pop.notify_all();
        for (std::thread &th : pool)
            th.join();
    };
    try {
        size_t seq = 0;
        for (nb::handle item : records) {
            Task task;
            task.seq = seq++;
            task.rec = own_ngeom_record(item);
            {
                std::unique_lock<std::mutex> lk(qm);
                q_can_push.wait(lk, [&] { return queue.size() < qcap; });
                queue.push_back(std::move(task));
            }
            q_can_pop.notify_one();
        }
    } catch (...) {
        finish(); // drain what was queued so every thread joins cleanly, then re-throw
        throw;
    }
    finish();
    {
        std::lock_guard<std::mutex> lk(em);
        if (!error.empty())
            throw std::runtime_error("stream_ngeom tessellation failed: " + error);
    }
    return total;
}

static adacpp::ngeom::TessParams ngeom_tess_params(const std::string &pipeline, double deflection, double angular_deg,
                                                   double model_scale, bool pin_boundary, bool capture_face_ranges) {
    auto track = adacpp::ngeom::parse_track(pipeline);
    if (!track) // unknown track = error, not a silent fallback (same contract as stream_step_to_glb)
        throw std::runtime_error("unknown tessellation pipeline: '" + pipeline + "'");
    adacpp::ngeom::TessParams tp;
    tp.track = *track;
    tp.libtess2.pin_boundary = pin_boundary;
    tp.deflection = deflection;
    tp.max_angle = angular_deg * 3.14159265358979323846 / 180.0;
    tp.model_scale = model_scale; // >0 => adaptive per-surface density
    tp.capture_face_ranges = capture_face_ranges;
    // Watertight seam-weld opt-in for the record streamer (parity with tessellate_stream_impl):
    // route shared near-full cap/wall faces of a thick curved shell through boundary-first CDT so
    // the per-solid weld closes the cap<->wall seam. Env-gated so the caller (adapy converter) can
    // scope it per-job to shell/gxml sources; default off keeps the crane/plate paths untouched.
    if (const char *e = std::getenv("ADA_TESS_WT_CDT_FULL_PATCH"))
        tp.libtess2.cdt_full_patch = std::atoi(e) != 0;
    return tp;
}

// The GLB/OBJ/STL emit audit dict: walk counters + the per-conversion tessellation-health
// counters (the same numbers the [GEOMHEALTH-JSON] stderr line carries), so callers can gate on
// faces_dropped without scraping stderr. Field names match ngeom_emit_stats_dict where shared.
static nb::dict ngeom_tess_stats_dict(const NgeomTessStats &st, double unit_scale) {
    nb::dict d;
    d["solids_in"] = st.solids_in;
    d["solids_out"] = st.solids_out;
    d["solids_skipped"] = st.solids_skipped;
    d["instances_out"] = st.instances_out;
    d["unit_scale"] = unit_scale;
    d["triangles"] = st.triangles;
    d["faces_total"] = adacpp::ngeom::tess_total_faces();
    d["faces_dropped"] = adacpp::ngeom::tess_dropped_faces();
    d["faces_suspect"] = adacpp::ngeom::tess_suspect_faces();
    nb::dict reasons;
    for (const auto &[k, v] : adacpp::ngeom::tess_dropped_by_surface())
        reasons[k.c_str()] = v;
    d["drop_reasons"] = reasons;
    return d;
}

// NGEOM records -> GLB file. Record front-end + the stream_step_to_glb back half: one spill lane
// (ordered commits keep output deterministic), merge-by-colour GLB with the viewer's structure
// (per-solid draw ranges, assembly paths from the records, inline EXT_meshopt when `meshopt`).
static nb::dict stream_ngeom_to_glb_impl(nb::iterable records, const std::string &out_path, double deflection,
                                         double angular_deg, int num_threads, bool meshopt, double model_scale,
                                         const std::string &pipeline, bool pin_boundary, double unit_scale) {
    adacpp::prof::StepProfiler prof("stream_ngeom_to_glb");
    adacpp::tune_malloc_for_streaming();    // bound streaming peak RSS before the pool
    adacpp::ngeom::reset_tess_face_stats(); // count dropped faces across this conversion (audit health flag)
    // capture_face_ranges: per-face colours (when a blob carries them) must split into per-colour
    // materials, matching the STEP core; the picking extras stay off (ranges dropped after split).
    adacpp::ngeom::TessParams tp = ngeom_tess_params(pipeline, deflection, angular_deg, model_scale, pin_boundary,
                                                     /*capture_face_ranges=*/true);
    int nthreads = num_threads > 0 ? num_threads : (int) adacpp::effective_concurrency();

    std::string tmpl = adacpp::temp_template("adacpp_glb");
    char *dir = ::mkdtemp(tmpl.data());
    if (!dir)
        throw std::runtime_error("stream_ngeom_to_glb: cannot create spill dir");
    const std::string spill = dir;
    bool ok = false;
    NgeomTessStats st;
    try { // lane scoped so its temp files are removed before the rmdir
        adacpp::glb::GlbSpillWriter lane(spill, 0);
        st = stream_ngeom_tess_pump(records, tp, nthreads, unit_scale, /*split_by_face_colour=*/true,
                                    [&](std::vector<adacpp::glb::GlbSolid> &parts) {
                                        for (adacpp::glb::GlbSolid &part : parts)
                                            lane.add(part); // spilled/buffered immediately
                                    });
        prof.phase("stream(decode+tess+spill)");
        std::vector<adacpp::glb::GlbSpillWriter *> lane_ptrs{&lane};
        // Schema-complete ADA_EXT_data (empty design/sim lists) — same default as the STEP core.
        const std::string ada_ext = adacpp::ada_ext::AdaDesignAndAnalysisExtension{}.to_json();
        ok = adacpp::glb::write_glb_merged(out_path, lane_ptrs, ada_ext, meshopt);
        prof.phase(meshopt ? "write_glb_merged(meshopt)" : "write_glb_merged");
    } catch (...) {
        ::rmdir(spill.c_str());
        throw;
    }
    ::rmdir(spill.c_str());
    prof.note("threads", nthreads);
    if (adacpp::ngeom::tess_dropped_faces() || adacpp::ngeom::tess_suspect_faces())
        std::fprintf(stderr, "[GEOMHEALTH-JSON] %s\n", adacpp::ngeom::tess_geomhealth_json().c_str());
    if (!ok)
        throw std::runtime_error("stream_ngeom_to_glb: GLB write failed");
    return ngeom_tess_stats_dict(st, unit_scale);
}

// NGEOM records -> binary STL / welded Wavefront OBJ. Record front-end + the stream_step_to_mesh
// back half (one MeshLane; each instance's world placement baked at commit; assemble_lanes writes
// the final file). Ordered commits keep the output byte-deterministic.
static nb::dict stream_ngeom_to_mesh_impl(nb::iterable records, const std::string &out_path, const std::string &fmt_s,
                                          double deflection, double angular_deg, int num_threads, double model_scale,
                                          const std::string &pipeline, bool pin_boundary, double unit_scale) {
    const std::optional<adacpp::MeshFormat> parsed = parse_mesh_format(fmt_s);
    if (!parsed)
        throw std::runtime_error("stream_ngeom_to_mesh: fmt must be 'obj' or 'stl', got '" + fmt_s + "'");
    const adacpp::MeshFormat fmt = *parsed;
    static const std::array<float, 16> kIdentity = {1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1};
    adacpp::prof::StepProfiler prof("stream_ngeom_to_mesh");
    adacpp::tune_malloc_for_streaming();
    adacpp::ngeom::reset_tess_face_stats();
    adacpp::ngeom::TessParams tp = ngeom_tess_params(pipeline, deflection, angular_deg, model_scale, pin_boundary,
                                                     /*capture_face_ranges=*/false);
    int nthreads = num_threads > 0 ? num_threads : (int) adacpp::effective_concurrency();

    std::string tmpl = adacpp::temp_template("adacpp_mesh");
    char *dir = ::mkdtemp(tmpl.data());
    if (!dir)
        throw std::runtime_error("stream_ngeom_to_mesh: cannot create spill dir");
    const std::string spill = dir;
    // OBJ: the unit goes to the lane, which places the corners in double, as in stream_step_to_mesh. STL holds 32-bit
    // floats, and is scaled by the pump in those before the placement, as GLB is.
    const bool obj = fmt == adacpp::MeshFormat::OBJ;
    const double pump_scale = obj ? 1.0 : unit_scale, lane_scale = obj ? unit_scale : 1.0;
    long total = -1;
    NgeomTessStats st;
    try {
        std::deque<adacpp::meshwrite::MeshLane> lanes;
        lanes.emplace_back(spill, 0, fmt);
        adacpp::meshwrite::MeshLane &lane = lanes.front();
        st = stream_ngeom_tess_pump(
            records, tp, nthreads, pump_scale, /*split_by_face_colour=*/false,
            [&](std::vector<adacpp::glb::GlbSolid> &parts) {
                for (adacpp::glb::GlbSolid &part : parts) {
                    const size_t ninst = part.transforms.empty() ? 1 : part.transforms.size();
                    for (size_t k = 0; k < ninst; ++k) {
                        const std::array<float, 16> &M = part.transforms.empty() ? kIdentity : part.transforms[k];
                        lane.add_instance(part.positions, part.indices, M, lane_scale); // see above
                    }
                }
            });
        prof.phase("stream(decode+tess+bake)");
        lane.flush();
        total = adacpp::meshwrite::assemble_lanes(out_path, lanes, fmt);
        prof.phase("assemble");
        lanes.clear(); // remove lane temp files (destructors) before the rmdir
    } catch (...) {
        ::rmdir(spill.c_str());
        throw;
    }
    ::rmdir(spill.c_str());
    prof.note("threads", nthreads);
    if (adacpp::ngeom::tess_dropped_faces() || adacpp::ngeom::tess_suspect_faces())
        std::fprintf(stderr, "[GEOMHEALTH-JSON] %s\n", adacpp::ngeom::tess_geomhealth_json().c_str());
    if (total < 0)
        throw std::runtime_error("stream_ngeom_to_mesh: file write failed");
    return ngeom_tess_stats_dict(st, unit_scale);
}

// One NGEOM blob -> the SPF text of its IFC geometry-body entity graph ONLY (the IfcAdvancedBrep /
// analytic-solid faces/edges/surfaces lines), numbered from `first_id`. No header/footer, no product
// or spatial entities, no styling — the caller (adapy's streaming IFC writer) splices the fragment
// into its own file and hand-authors the TYPED wrapper (IfcShapeRepresentation -> IfcPlate/...)
// around the returned body item id. This is what lets typed, round-trippable products keep the
// ~µs/face C++ geometry emit (stream_ngeom_to_ifc's proxy wrapper made every product an
// IfcBuildingElementProxy). The body-graph emitter is ifc_emit::BrepEmitter::emit_solid — the same
// machinery emit_solid_ifc wraps — so fragment output is byte-identical to the file writers' bodies.
//
// Returns (spf_text, next_id, body_item_id, rep_type):
//   spf_text     the entity lines, ids first_id..next_id-1 (children before parents)
//   next_id      the next free entity id (pass to a subsequent call to keep numbering contiguous)
//   body_item_id id of the top representation item (the IfcAdvancedBrep / IfcExtrudedAreaSolid / ...),
//                or 0 when the root is unrepresentable OR any face dropped — the caller must then
//                DISCARD spf_text and take its Python fallback (partial geometry is never a success:
//                "no geometry left behind")
//   rep_type     the matching IfcShapeRepresentation.RepresentationType ("AdvancedBrep" /
//                "SweptSolid" / "CSG" / "AdvancedSweptSolid"); "" when body_item_id is 0
// The blob must hold exactly one root (adapy serializes one solid_geom() per object); anything else
// raises. The geometry-body entities are schema-invariant across IFC4/IFC4X3, so no schema parameter.
static nb::tuple ngeom_to_ifc_body_spf_impl(nb::bytes blob, long first_id, double deflection, double angular_deg) {
    adacpp::ngeom::NgeomDoc doc = adacpp::ngeom::decode(reinterpret_cast<const uint8_t *>(blob.c_str()), blob.size());
    if (doc.roots.size() != 1)
        throw std::runtime_error("ngeom_to_ifc_body_spf: blob must hold exactly one root, got " +
                                 std::to_string(doc.roots.size()));
    // BrepEmitter::emit pre-increments, so seed at first_id-1 to number entities from first_id.
    adacpp::ifc_emit::BrepEmitter em(first_id - 1, nullptr, deflection, angular_deg);
    std::string buf, rep_type;
    long body = em.emit_solid(buf, doc.roots[0], rep_type);
    if (body && em.stats().faces_dropped > 0)
        body = 0; // strict: a partially-emitted shell is a failure, not a smaller success
    if (!body)
        return nb::make_tuple(nb::str(""), first_id, (long) 0, nb::str(""));
    return nb::make_tuple(nb::str(buf.c_str(), buf.size()), em.current_id() + 1, body,
                          nb::str(rep_type.c_str(), rep_type.size()));
}

// EmitStats::shell_notes, for the stats dict of every STEP writer: always there, empty if all shells close.
static nb::dict shell_notes_dict(const adacpp::ifc_emit::EmitStats &geom) {
    nb::dict notes;
    for (const auto &[what, n] : geom.shell_notes)
        notes[what.c_str()] = n;
    return notes;
}

// The two counts of StepFormCounts, for the stats dict of every STEP writer.
static void add_form_counts(nb::dict &d, const StepFormCounts &forms) {
    nb::dict not_brep, not_exact;
    for (const auto &[type, n] : forms.not_brep)
        not_brep[type.c_str()] = n;
    for (const auto &[why, n] : forms.not_exact)
        not_exact[why.c_str()] = n;
    d["not_brep"] = not_brep;
    d["not_exact"] = not_exact;
}

// The shared stats dict for the two NGEOM-record writers (mirrors stream_step_to_step's audit).
static nb::dict ngeom_emit_stats_dict(const adacpp::ifc_emit::FileStats &fs) {
    nb::dict d;
    d["solids_in"] = fs.solids_in;
    d["solids_out"] = fs.solids_out;
    d["instances_out"] = fs.instances_out;
    d["solids_skipped"] = fs.products_skipped;
    d["unit_scale"] = fs.unit_scale;
    d["faces_in"] = fs.geom.faces_in;
    d["faces_out"] = fs.geom.faces_out;
    d["faces_dropped"] = fs.geom.faces_dropped;
    d["edges_analytic"] = fs.geom.edges_analytic;
    d["edges_polyline_approx"] = fs.geom.edges_polyline_approx;
    d["edges_degenerate"] = fs.geom.edges_degenerate;
    d["sweeps_faceted"] = fs.geom.sweeps_faceted;
    nb::dict reasons;
    for (const auto &[k, v] : fs.geom.drop_reasons)
        reasons[k.c_str()] = v;
    d["drop_reasons"] = reasons;
    return d;
}

// triangulate_polygon: planar constrained Delaunay (detria) of an outline + holes. OCC-free, so it
// is in the native AND the pyodide build. Each loop is coerced through numpy.ascontiguousarray, so
// lists of tuples, (n, 2) arrays of any float/int dtype and strided views are all accepted.
static nb::tuple triangulate_polygon_impl(nb::handle loops_obj) {
    nb::module_ np = nb::module_::import_("numpy");
    nb::object asarray = np.attr("ascontiguousarray");
    nb::object f64 = np.attr("float64");
    if (!nb::isinstance<nb::sequence>(loops_obj) || nb::isinstance<nb::str>(loops_obj))
        throw std::invalid_argument("triangulate_polygon: loops must be a sequence of (n, 2) arrays");
    std::vector<std::vector<std::array<double, 2>>> loops;
    size_t li = 0;
    for (nb::handle item : loops_obj) {
        nb::object arr = asarray(item, "dtype"_a = f64);
        nb::ndarray<const double, nb::ndim<2>, nb::device::cpu> a;
        if (!nb::try_cast(arr, a) || a.shape(1) != 2)
            throw std::invalid_argument("triangulate_polygon: loops[" + std::to_string(li) +
                                        "] must be an array-like of shape (n, 2)");
        std::vector<std::array<double, 2>> lp(a.shape(0));
        for (size_t i = 0; i < a.shape(0); ++i)
            lp[i] = {a(i, 0), a(i, 1)};
        loops.push_back(std::move(lp));
        ++li;
    }

    adacpp::ngeom::CdtPolyTriangulation r;
    {
        nb::gil_scoped_release release;
        r = adacpp::ngeom::triangulate_polygon_cdt(loops);
    }
    if (!r.ok)
        throw std::invalid_argument("triangulate_polygon: " + r.error);

    auto *verts = new std::vector<std::array<double, 2>>(std::move(r.verts));
    nb::capsule vown(verts, [](void *p) noexcept { delete static_cast<std::vector<std::array<double, 2>> *>(p); });
    auto *tris = new std::vector<std::array<uint32_t, 3>>(std::move(r.tris));
    nb::capsule town(tris, [](void *p) noexcept { delete static_cast<std::vector<std::array<uint32_t, 3>> *>(p); });
    size_t vshape[2] = {verts->size(), 2};
    size_t tshape[2] = {tris->size(), 3};
    auto va = nb::ndarray<nb::numpy, double, nb::ndim<2>>(verts->data()->data(), 2, vshape, vown);
    auto ta = nb::ndarray<nb::numpy, uint32_t, nb::ndim<2>>(tris->data()->data(), 2, tshape, town);
    return nb::make_tuple(va, ta);
}

// ----------------------------------------------------------------------------
// Shared cell-topology extraction, batched point classification, sweep seed
// balancing, and batched segment-vertex incidence (cell_topology.h / seed_balance.h)
// ----------------------------------------------------------------------------

static nb::list py_list_f64(const double *p, size_t n) {
    nb::list out;
    for (size_t i = 0; i < n; ++i)
        out.append(p[i]);
    return out;
}

static nb::list py_list_i(const std::vector<int> &v) {
    nb::list out;
    for (int x : v)
        out.append(x);
    return out;
}

static nb::tuple extract_cell_topology_impl(const std::vector<ShapeHandle> &shapes, std::optional<std::vector<int>> ids,
                                            double probe_rel, int normal_samples, int threads) {
    const size_t n = shapes.size();
    std::vector<int> cell_ids;
    if (ids.has_value()) {
        if (ids->size() != n)
            throw std::invalid_argument("extract_cell_topology: ids length must match shapes length");
        cell_ids = std::move(*ids);
    } else {
        cell_ids.resize(n);
        for (size_t i = 0; i < n; ++i)
            cell_ids[i] = static_cast<int>(i);
    }
    std::vector<TopoDS_Shape> raw_shapes;
    raw_shapes.reserve(n);
    for (size_t i = 0; i < n; ++i) {
        if (shapes[i].topods().IsNull())
            throw std::invalid_argument("extract_cell_topology: null shape at index " + std::to_string(i));
        raw_shapes.push_back(shapes[i].topods());
    }

    adacpp::cell_topo::TopologyResult res;
    {
        nb::gil_scoped_release release;
        res = adacpp::cell_topo::extract_cell_topology(raw_shapes, cell_ids, probe_rel, normal_samples, threads);
    }

    nb::list py_verts;
    for (const auto &v : res.vertices) {
        nb::dict d;
        d["id"] = v.id;
        d["p"] = py_list_f64(v.p.data(), 3);
        py_verts.append(std::move(d));
    }

    nb::list py_edges;
    for (const auto &e : res.edges) {
        nb::dict d;
        d["id"] = e.id;
        d["verts"] = py_list_i(e.verts);
        d["mid"] = py_list_f64(e.mid.data(), 3);
        d["start"] = py_list_f64(e.start.data(), 3);
        d["end"] = py_list_f64(e.end.data(), 3);
        d["kind"] = e.kind;
        d["length"] = e.length;
        py_edges.append(std::move(d));
    }

    nb::list py_faces;
    for (const auto &f : res.faces) {
        nb::dict d;
        d["id"] = f.id;
        d["edges"] = py_list_i(f.edges);
        d["surface"] = f.surface;
        d["centroid"] = py_list_f64(f.centroid.data(), 3);
        d["point"] = py_list_f64(f.centroid.data(), 3);
        d["area"] = f.area;
        if (f.has_normals) {
            nb::list nlist;
            for (const auto &nv : f.normals)
                nlist.append(py_list_f64(nv.data(), 3));
            d["normals"] = std::move(nlist);
            d["normal"] = py_list_f64(f.normal.data(), 3);
        } else if (f.has_normal) {
            d["normal"] = py_list_f64(f.normal.data(), 3);
        }
        py_faces.append(std::move(d));
    }

    nb::list py_cells;
    for (const auto &c : res.cells) {
        nb::dict d;
        d["id"] = c.id;
        d["faces"] = py_list_i(c.faces);
        d["centroid"] = py_list_f64(c.centroid.data(), 3);
        d["bbox"] = py_list_f64(c.bbox.data(), 6);
        d["volume"] = c.volume;
        nb::dict probes;
        for (size_t j = 0; j < c.faces.size(); ++j) {
            nb::list pair;
            pair.append(c.probes[j][0]);
            pair.append(c.probes[j][1]);
            probes[nb::str(std::to_string(c.faces[j]).c_str())] = std::move(pair);
        }
        d["probes"] = std::move(probes);
        py_cells.append(std::move(d));
    }

    nb::dict topo;
    topo["schema"] = "ada.hexpipe/cell-topology@1";
    topo["vertices"] = std::move(py_verts);
    topo["edges"] = std::move(py_edges);
    topo["faces"] = std::move(py_faces);
    topo["cells"] = std::move(py_cells);

    nb::dict edge_handles;
    for (size_t eid = 0; eid < res.edge_shapes.size(); ++eid) {
        edge_handles[nb::int_(eid)] = ShapeHandle(res.edge_shapes[eid]);
    }

    return nb::make_tuple(std::move(topo), std::move(edge_handles));
}

static nb::list classify_points_batch_impl(const std::vector<ShapeHandle> &solids, nb::sequence point_lists, double tol,
                                           int threads) {
    const size_t n = solids.size();
    if (nb::len(point_lists) != n)
        throw std::invalid_argument("classify_points_batch: solids and point_lists lengths must match");

    std::vector<TopoDS_Shape> raw_solids;
    raw_solids.reserve(n);
    for (size_t i = 0; i < n; ++i) {
        if (solids[i].topods().IsNull())
            throw std::invalid_argument("classify_points_batch: null solid at index " + std::to_string(i));
        raw_solids.push_back(solids[i].topods());
    }

    nb::object asarray_fn;
    nb::object f64_dtype;
    auto ensure_numpy = [&]() {
        if (!asarray_fn.is_valid()) {
            nb::module_ np = nb::module_::import_("numpy");
            asarray_fn = np.attr("asarray");
            f64_dtype = np.attr("float64");
        }
    };

    std::vector<std::vector<std::array<double, 3>>> pts_vec(n);
    for (size_t i = 0; i < n; ++i) {
        nb::object item = point_lists[i];
        nb::ndarray<const double, nb::ndim<2>, nb::device::cpu> arr;
        if (!nb::try_cast(item, arr)) {
            ensure_numpy();
            nb::object conv = asarray_fn(item, "dtype"_a = f64_dtype);
            if (!nb::try_cast(conv, arr)) {
                // Allow empty 1D sequence (e.g. []) as (0, 3).
                nb::ndarray<const double, nb::ndim<1>, nb::device::cpu> arr1;
                if (nb::try_cast(conv, arr1) && arr1.shape(0) == 0)
                    continue;
                throw std::invalid_argument("classify_points_batch: point_lists[" + std::to_string(i) +
                                            "] must have shape (m, 3)");
            }
        }
        if (arr.shape(1) != 3) {
            throw std::invalid_argument("classify_points_batch: point_lists[" + std::to_string(i) +
                                        "] must have shape (m, 3)");
        }
        const size_t m = arr.shape(0);
        pts_vec[i].resize(m);
        for (size_t j = 0; j < m; ++j)
            pts_vec[i][j] = {arr(j, 0), arr(j, 1), arr(j, 2)};
    }

    std::vector<std::vector<int8_t>> raw_out;
    {
        nb::gil_scoped_release release;
        raw_out = adacpp::cell_topo::classify_points_batch(raw_solids, pts_vec, tol, threads);
    }

    nb::list out;
    for (size_t i = 0; i < n; ++i) {
        auto *heap = new std::vector<int8_t>(std::move(raw_out[i]));
        nb::capsule owner(heap, [](void *p) noexcept { delete static_cast<std::vector<int8_t> *>(p); });
        size_t shape[1] = {heap->size()};
        out.append(nb::ndarray<nb::numpy, int8_t, nb::ndim<1>>(heap->data(), 1, shape, owner));
    }
    return out;
}

static nb::dict balance_sweep_seeds_impl(
    int n_edges, const std::vector<int> &base_ndiv, const std::vector<double> &edge_len,
    const std::vector<int> &cell_ids, const std::vector<double> &cell_vols,
    const std::vector<std::vector<std::vector<int>>> &cell_rails,
    const std::vector<std::vector<std::pair<std::vector<int>, std::vector<int>>>> &cell_rail_pairs,
    const std::vector<std::vector<std::tuple<int, std::vector<int>, std::vector<int>>>> &cell_sides,
    const std::vector<int> &cell_nlmin, int max_rounds, int max_cap, int step) {
    adacpp::seed_balance::BalanceResult r;
    {
        nb::gil_scoped_release release;
        r = adacpp::seed_balance::balance_sweep_seeds(n_edges, base_ndiv, edge_len, cell_ids, cell_vols, cell_rails,
                                                      cell_rail_pairs, cell_sides, cell_nlmin, max_rounds, max_cap,
                                                      step);
    }
    nb::dict out;
    out["ndiv"] = std::move(r.ndiv);
    out["dropped_cells"] = std::move(r.dropped_cells);
    out["dropped_sides"] = std::move(r.dropped_sides);
    out["dropped_rails"] = std::move(r.dropped_rails);
    out["iterations"] = r.iterations;
    return out;
}

static std::vector<std::vector<int>> vt_on_segment_batch_impl(nb::object rep_obj, nb::object segs_obj, double tol) {
    using RepArr = nb::ndarray<const double, nb::ndim<2>, nb::c_contig, nb::device::cpu>;
    using SegArr = nb::ndarray<const int32_t, nb::ndim<2>, nb::c_contig, nb::device::cpu>;

    nb::object rep_keep = rep_obj;
    nb::object segs_keep = segs_obj;
    RepArr rep_arr;
    SegArr segs_arr;

    nb::object ascontig;
    nb::object f64_dtype;
    nb::object i32_dtype;
    auto ensure_np = [&]() {
        if (!ascontig.is_valid()) {
            nb::module_ np = nb::module_::import_("numpy");
            ascontig = np.attr("ascontiguousarray");
            f64_dtype = np.attr("float64");
            i32_dtype = np.attr("int32");
        }
    };

    size_t n_verts = 0;
    const double *rep_ptr = nullptr;
    if (!nb::try_cast(rep_keep, rep_arr)) {
        ensure_np();
        rep_keep = ascontig(rep_obj, "dtype"_a = f64_dtype);
        if (!nb::try_cast(rep_keep, rep_arr)) {
            nb::ndarray<const double, nb::ndim<1>, nb::c_contig, nb::device::cpu> r1;
            if (nb::try_cast(rep_keep, r1) && r1.shape(0) == 0) {
                n_verts = 0;
                rep_ptr = nullptr;
            } else {
                throw std::invalid_argument("vt_on_segment_batch: rep must have shape (V, 3)");
            }
        }
    }
    if (rep_arr.is_valid()) {
        if (rep_arr.shape(1) != 3)
            throw std::invalid_argument("vt_on_segment_batch: rep must have shape (V, 3)");
        n_verts = rep_arr.shape(0);
        rep_ptr = rep_arr.data();
    }

    size_t n_segs = 0;
    const int32_t *segs_ptr = nullptr;
    if (!nb::try_cast(segs_keep, segs_arr)) {
        ensure_np();
        segs_keep = ascontig(segs_obj, "dtype"_a = i32_dtype);
        if (!nb::try_cast(segs_keep, segs_arr)) {
            nb::ndarray<const int32_t, nb::ndim<1>, nb::c_contig, nb::device::cpu> s1;
            if (nb::try_cast(segs_keep, s1) && s1.shape(0) == 0) {
                n_segs = 0;
                segs_ptr = nullptr;
            } else {
                throw std::invalid_argument("vt_on_segment_batch: segs must have shape (E, 2)");
            }
        }
    }
    if (segs_arr.is_valid()) {
        if (segs_arr.shape(1) != 2)
            throw std::invalid_argument("vt_on_segment_batch: segs must have shape (E, 2)");
        n_segs = segs_arr.shape(0);
        segs_ptr = segs_arr.data();
    }

    std::vector<std::vector<int>> out;
    {
        nb::gil_scoped_release release;
        out = adacpp::seed_balance::vt_on_segment_batch(rep_ptr, n_verts, segs_ptr, n_segs, tol);
    }
    return out;
}

// ----------------------------------------------------------------------------
// OCC-free mesh acceleration kernels (mesh_kernels.h)
// ----------------------------------------------------------------------------

template <typename T> static nb::ndarray<nb::numpy, T, nb::ndim<1>> vec_to_np1d(std::vector<T> &&v) {
    auto *heap = new std::vector<T>(std::move(v));
    nb::capsule owner(heap, [](void *p) noexcept { delete static_cast<std::vector<T> *>(p); });
    size_t shape[1] = {heap->size()};
    return nb::ndarray<nb::numpy, T, nb::ndim<1>>(heap->data(), 1, shape, owner);
}

template <typename T>
static nb::ndarray<nb::numpy, T, nb::ndim<2>> vec_to_np2d(std::vector<T> &&v, size_t rows, size_t cols) {
    auto *heap = new std::vector<T>(std::move(v));
    nb::capsule owner(heap, [](void *p) noexcept { delete static_cast<std::vector<T> *>(p); });
    size_t shape[2] = {rows, cols};
    return nb::ndarray<nb::numpy, T, nb::ndim<2>>(heap->data(), 2, shape, owner);
}

// `ptr` points into `keep`. That is the caller's array, or the copy try_cast converted it into, which
// nothing else holds: it has to be kept here, not the object that was passed in.
template <typename T> struct Contig2D {
    nb::ndarray<const T, nb::ndim<2>, nb::c_contig, nb::device::cpu> keep;
    const T *ptr = nullptr;
    size_t rows = 0;
    size_t cols = 0;
};

template <typename T> struct Contig1D {
    nb::ndarray<const T, nb::ndim<1>, nb::c_contig, nb::device::cpu> keep;
    const T *ptr = nullptr;
    size_t len = 0;
};

// `obj`, or a ValueError when converting it to the integer type T would change a value: numpy and nanobind
// wrap and truncate without a message. What holds T already isn't looked at. `err_msg` starts with
// "function: argument must".
template <typename T> static nb::object exact_integers(nb::object obj, const std::string &err_msg) {
    nb::ndarray<const T, nb::device::cpu> same;
    if (nb::try_cast(obj, same, false))
        return obj;
    nb::module_ np = nb::module_::import_("numpy");
    nb::object given = np.attr("asarray")(obj);
    if (nb::cast<size_t>(given.attr("size")) == 0)
        return given;
    // As Python numbers, which compare exactly whatever their types; false for nan.
    auto number = [&](const char *which) { return np.attr("asarray")(given.attr(which)()).attr("tolist")(); };
    bool exact = number("min") >= nb::int_(std::numeric_limits<T>::min()) &&
                 number("max") <= nb::int_(std::numeric_limits<T>::max());
    const std::string kind = nb::cast<std::string>(given.attr("dtype").attr("kind"));
    if (exact && kind != "i" && kind != "u" && kind != "b") // trunc is faster, but raises for a nan object
        exact = nb::cast<bool>(
            np.attr("array_equal")(given, kind == "f" ? np.attr("trunc")(given) : np.attr("floor_divide")(given, 1)));
    if (!exact)
        throw std::invalid_argument(err_msg.substr(0, err_msg.find(" must")) + " has a value that is not a whole " +
                                    "number the type of the argument can hold");
    return given;
}

template <typename T>
static Contig2D<T> coerce_contig_2d(nb::object obj, size_t expected_cols, const char *dtype_name,
                                    const std::string &err_msg) {
    Contig2D<T> out;
    if constexpr (std::is_integral_v<T>)
        obj = exact_integers<T>(std::move(obj), err_msg);
    if (!nb::try_cast(obj, out.keep)) {
        nb::module_ np = nb::module_::import_("numpy");
        obj = np.attr("ascontiguousarray")(obj, "dtype"_a = np.attr(dtype_name));
        if (!nb::try_cast(obj, out.keep)) {
            nb::ndarray<const T, nb::ndim<1>, nb::c_contig, nb::device::cpu> arr1;
            if (expected_cols > 0 && nb::try_cast(obj, arr1) && arr1.shape(0) == 0) {
                out.rows = 0;
                out.cols = expected_cols;
                out.ptr = nullptr;
                return out;
            }
            throw std::invalid_argument(err_msg);
        }
    }
    if (expected_cols > 0 && out.keep.shape(1) != expected_cols)
        throw std::invalid_argument(err_msg);
    out.rows = out.keep.shape(0);
    out.cols = out.keep.shape(1);
    out.ptr = out.keep.data();
    return out;
}

template <typename T>
static Contig1D<T> coerce_contig_1d(nb::object obj, const char *dtype_name, const std::string &err_msg) {
    Contig1D<T> out;
    if constexpr (std::is_integral_v<T>)
        obj = exact_integers<T>(std::move(obj), err_msg);
    if (!nb::try_cast(obj, out.keep)) {
        nb::module_ np = nb::module_::import_("numpy");
        obj = np.attr("ascontiguousarray")(obj, "dtype"_a = np.attr(dtype_name));
        if (!nb::try_cast(obj, out.keep))
            throw std::invalid_argument(err_msg);
    }
    out.len = out.keep.shape(0);
    out.ptr = out.keep.data();
    return out;
}

static nb::dict extract_mesh_skin_impl(nb::object nodes_obj, nb::object hex_conn_obj, nb::object hex_cids_obj,
                                       nb::object wedge_conn_obj, nb::object wedge_cids_obj) {
    auto nodes =
        coerce_contig_2d<double>(std::move(nodes_obj), 3, "float64", "extract_mesh_skin: nodes must have shape (N, 3)");
    auto hex_conn = coerce_contig_2d<int64_t>(std::move(hex_conn_obj), 8, "int64",
                                              "extract_mesh_skin: hex_conn must have shape (Nh, 8)");
    auto hex_cids =
        coerce_contig_1d<int64_t>(std::move(hex_cids_obj), "int64", "extract_mesh_skin: hex_cids must be 1D int64");
    auto wedge_conn = coerce_contig_2d<int64_t>(std::move(wedge_conn_obj), 6, "int64",
                                                "extract_mesh_skin: wedge_conn must have shape (Nw, 6)");
    auto wedge_cids =
        coerce_contig_1d<int64_t>(std::move(wedge_cids_obj), "int64", "extract_mesh_skin: wedge_cids must be 1D int64");

    if (hex_cids.len != hex_conn.rows)
        throw std::invalid_argument("extract_mesh_skin: hex_cids length must match hex_conn rows");
    if (wedge_cids.len != wedge_conn.rows)
        throw std::invalid_argument("extract_mesh_skin: wedge_cids length must match wedge_conn rows");

    adacpp::mesh_kernels::MeshSkinResult res;
    {
        nb::gil_scoped_release release;
        res = adacpp::mesh_kernels::extract_mesh_skin(nodes.ptr, nodes.rows, hex_conn.ptr, hex_cids.ptr, hex_conn.rows,
                                                      wedge_conn.ptr, wedge_cids.ptr, wedge_conn.rows);
    }

    const size_t n_skin = res.owners.size();
    nb::dict out;
    out["centres"] = vec_to_np2d<double>(std::move(res.centres), n_skin, 3);
    out["normals"] = vec_to_np2d<double>(std::move(res.normals), n_skin, 3);
    out["owners"] = vec_to_np1d<int64_t>(std::move(res.owners));
    out["skin_area"] = res.skin_area;
    return out;
}

static nb::ndarray<nb::numpy, double, nb::ndim<2>> solve_laplace_impl(int n_int, nb::object edges_ii_obj,
                                                                      nb::object edges_ib_obj, nb::object deg_obj,
                                                                      nb::object rhs_b_obj, double tol, int max_iter) {
    if (n_int < 0)
        throw std::invalid_argument("solve_laplace: n_int must be >= 0");

    auto edges_ii = coerce_contig_2d<int64_t>(std::move(edges_ii_obj), 2, "int64",
                                              "solve_laplace: edges_ii must have shape (M, 2)");
    auto edges_ib = coerce_contig_2d<int64_t>(std::move(edges_ib_obj), 2, "int64",
                                              "solve_laplace: edges_ib must have shape (K, 2)");
    auto deg = coerce_contig_1d<double>(std::move(deg_obj), "float64", "solve_laplace: deg must be 1D float64");
    auto rhs_b =
        coerce_contig_2d<double>(std::move(rhs_b_obj), 0, "float64", "solve_laplace: rhs_b must have shape (Nb, C)");

    const size_t n = static_cast<size_t>(n_int);
    if (deg.len != n)
        throw std::invalid_argument("solve_laplace: deg length must match n_int");

    std::vector<double> sol;
    {
        nb::gil_scoped_release release;
        sol = adacpp::mesh_kernels::solve_laplace(n, edges_ii.ptr, edges_ii.rows, edges_ib.ptr, edges_ib.rows, deg.ptr,
                                                  rhs_b.ptr, rhs_b.rows, rhs_b.cols, tol, max_iter);
    }

    return vec_to_np2d<double>(std::move(sol), n, rhs_b.cols);
}

static nb::dict cap_repair_impl(nb::object quads_obj, nb::object tris_obj, nb::object xy_obj, nb::object fixed_mask_obj,
                                double qmin) {
    auto quads =
        coerce_contig_2d<int32_t>(std::move(quads_obj), 4, "int32", "cap_repair: quads must have shape (Nq, 4)");
    auto tris = coerce_contig_2d<int32_t>(std::move(tris_obj), 3, "int32", "cap_repair: tris must have shape (Nt, 3)");
    auto xy = coerce_contig_2d<double>(std::move(xy_obj), 2, "float64", "cap_repair: xy must have shape (Nn, 2)");
    auto fixed_mask =
        coerce_contig_1d<uint8_t>(std::move(fixed_mask_obj), "uint8", "cap_repair: fixed_mask must be 1D uint8");

    if (fixed_mask.len != xy.rows)
        throw std::invalid_argument("cap_repair: fixed_mask length must match xy rows");

    adacpp::mesh_kernels::CapRepairResult res;
    {
        nb::gil_scoped_release release;
        res = adacpp::mesh_kernels::cap_repair(quads.ptr, quads.rows, tris.ptr, tris.rows, xy.ptr, xy.rows,
                                               fixed_mask.ptr, qmin);
    }

    const size_t nq_out = res.quads.size() / 4;
    const size_t nt_out = res.tris.size() / 3;
    nb::dict out;
    out["quads"] = vec_to_np2d<int32_t>(std::move(res.quads), nq_out, 4);
    out["tris"] = vec_to_np2d<int32_t>(std::move(res.tris), nt_out, 3);
    out["xy"] = vec_to_np2d<double>(std::move(res.xy), xy.rows, 2);
    out["moved"] = vec_to_np1d<int32_t>(std::move(res.moved));
    out["nsplit"] = res.nsplit;
    return out;
}

void cad_module(nb::module_ &m) {
    // Kernel-agnostic mesh / color / group types live in cad — they're the
    // surface every backend (native OCCT, wasm OCCT, future CGAL) speaks.
    nb::enum_<MeshType>(m, "MeshType")
        .value("POINTS", MeshType::POINTS)
        .value("LINES", MeshType::LINES)
        .value("LINE_LOOP", MeshType::LINE_LOOP)
        .value("LINE_STRIP", MeshType::LINE_STRIP)
        .value("TRIANGLES", MeshType::TRIANGLES)
        .value("TRIANGLE_STRIP", MeshType::TRIANGLE_STRIP)
        .value("TRIANGLE_FAN", MeshType::TRIANGLE_FAN);

    nb::class_<Color>(m, "Color")
        .def_rw("r", &Color::r)
        .def_rw("g", &Color::g)
        .def_rw("b", &Color::b)
        .def_rw("a", &Color::a);

    nb::class_<GroupReference>(m, "GroupReference")
        .def_ro("node_id", &GroupReference::node_id)
        .def_ro("start", &GroupReference::start)
        .def_ro("length", &GroupReference::length)
        .def_ro("vstart", &GroupReference::vstart)
        .def_ro("vlength", &GroupReference::vlength);

    // Expose the bulk buffers as zero-copy, read-only NumPy views instead of
    // copying each std::vector into a Python list on every access (the old
    // def_ro behaviour via nanobind/stl/vector.h). For a mesh with thousands of
    // triangles this turns an O(n) per-access PyObject allocation into a cheap
    // array view. ``nb::find(self)`` is the owning Python Mesh, passed as the
    // ndarray owner so the underlying vector stays alive while the view exists.
    // Empty vectors are returned as length-0 arrays (data() may be null, which
    // is valid for a zero-element shape).
    nb::class_<Mesh>(m, "Mesh")
        .def_ro("id", &Mesh::id)
        .def_prop_ro("positions",
                     [](Mesh &self) {
                         return nb::ndarray<nb::numpy, const float, nb::ndim<1>>(
                             self.positions.data(), {self.positions.size()}, nb::find(self));
                     })
        .def_prop_ro("indices",
                     [](Mesh &self) {
                         return nb::ndarray<nb::numpy, const uint32_t, nb::ndim<1>>(
                             self.indices.data(), {self.indices.size()}, nb::find(self));
                     })
        .def_prop_ro("normals",
                     [](Mesh &self) {
                         return nb::ndarray<nb::numpy, const float, nb::ndim<1>>(self.normals.data(),
                                                                                 {self.normals.size()}, nb::find(self));
                     })
        .def_prop_ro("edges",
                     [](Mesh &self) {
                         return nb::ndarray<nb::numpy, const uint32_t, nb::ndim<1>>(
                             self.edges.data(), {self.edges.size()}, nb::find(self));
                     })
        .def(
            "spike_stats",
            [](Mesh &self, double aspect_min, double outlier_k) {
                // Crows-nest tessellation-spike scan (same detector as the viewer's client-side
                // meshStats.ts) — usable from Python for audits/CI without the browser.
                adacpp::geom::SpikeStats s; // a mesh of lines or points has no triangles
                if (self.mesh_type == MeshType::TRIANGLES)
                    s = adacpp::geom::mesh_spike_stats(self.positions, self.indices, aspect_min, outlier_k);
                nb::dict d;
                d["max_spike"] = s.max_spike;
                d["spike_tris"] = s.spike_tris;
                d["triangles"] = s.triangles;
                return d;
            },
            nb::arg("aspect_min") = 8.0, nb::arg("outlier_k") = 4.0,
            "Crows-nest distortion stats {max_spike, spike_tris, triangles} for this tessellated mesh.")
        .def_ro("mesh_type", &Mesh::mesh_type)
        .def_ro("color", &Mesh::color)
        .def_ro("groups", &Mesh::group_reference);

    // Free-function form: crows-nest distortion scan over raw (positions, indices) numpy arrays — for
    // audits/CI that hold geometry from any source, not only a tessellate_stream Mesh. Same detector
    // as Mesh.spike_stats and the viewer's client-side meshStats.ts.
    m.def(
        "mesh_spike_stats",
        [](nb::ndarray<const float, nb::ndim<1>, nb::c_contig, nb::device::cpu> positions, nb::object indices,
           double aspect_min, double outlier_k) {
            auto idx =
                coerce_contig_1d<uint32_t>(std::move(indices), "uint32", "mesh_spike_stats: indices must be 1D uint32");
            std::vector<float> p(positions.data(), positions.data() + positions.size());
            std::vector<uint32_t> ix(idx.ptr, idx.ptr + idx.len);
            adacpp::geom::SpikeStats s = adacpp::geom::mesh_spike_stats(p, ix, aspect_min, outlier_k);
            nb::dict d;
            d["max_spike"] = s.max_spike;
            d["spike_tris"] = s.spike_tris;
            d["triangles"] = s.triangles;
            return d;
        },
        nb::arg("positions"), nb::arg("indices"), nb::arg("aspect_min") = 8.0, nb::arg("outlier_k") = 4.0,
        "Crows-nest distortion stats {max_spike, spike_tris, triangles} for a flat (positions, indices) mesh.");

    nb::class_<StepRootMeta>(m, "StepRootMeta")
        .def_ro("id", &StepRootMeta::id)
        .def_ro("guid", &StepRootMeta::guid)
        .def_ro("has_color", &StepRootMeta::has_color)
        .def_ro("color", &StepRootMeta::color)
        .def_ro("transforms", &StepRootMeta::transforms)
        .def_ro("instance_paths", &StepRootMeta::instance_paths);

    // Inner classes first — ImprintResult exposes vectors of these.
    nb::class_<ImprintedEdge>(m, "ImprintedEdge")
        .def_ro("start", &ImprintedEdge::start)
        .def_ro("end", &ImprintedEdge::end);

    nb::class_<ImprintedFace>(m, "ImprintedFace")
        .def_ro("origin", &ImprintedFace::origin)
        .def_ro("normal", &ImprintedFace::normal)
        .def_ro("ref_direction", &ImprintedFace::ref_direction)
        .def_ro("loops", &ImprintedFace::loops);

    nb::class_<adacpp::sweepcut::Result>(m, "SweepCutResult")
        .def_ro("brep", &adacpp::sweepcut::Result::brep)
        .def_ro("owners", &adacpp::sweepcut::Result::owners)
        .def_ro("cell_volume", &adacpp::sweepcut::Result::cell_volume)
        .def_ro("body_volume_in", &adacpp::sweepcut::Result::body_volume_in)
        .def_ro("body_volume_out", &adacpp::sweepcut::Result::body_volume_out)
        .def_ro("body_volume_given", &adacpp::sweepcut::Result::body_volume_given)
        .def_ro("invalid_bodies", &adacpp::sweepcut::Result::invalid_bodies)
        .def_ro("uncut_cells", &adacpp::sweepcut::Result::uncut_cells)
        .def_ro("conformal", &adacpp::sweepcut::Result::conformal)
        .def_ro("heal_report", &adacpp::sweepcut::Result::heal_report)
        .def_ro("tools_built", &adacpp::sweepcut::Result::tools_built)
        .def_ro("tools_failed", &adacpp::sweepcut::Result::tools_failed)
        .def_ro("overlaps_absorbed", &adacpp::sweepcut::Result::overlaps_absorbed)
        .def_ro("result_valid", &adacpp::sweepcut::Result::result_valid)
        .def_ro("warnings", &adacpp::sweepcut::Result::warnings);

    nb::class_<ImprintResult>(m, "ImprintResult")
        .def_ro("vertices", &ImprintResult::vertices)
        .def_ro("edges", &ImprintResult::edges)
        .def_ro("faces", &ImprintResult::faces)
        .def_ro("sources", &ImprintResult::sources)
        .def_ro("curve_sources", &ImprintResult::curve_sources)
        .def_ro("free_edges", &ImprintResult::free_edges);

    nb::class_<PcurveData>(m, "PcurveData")
        .def_ro("has_pcurve", &PcurveData::has_pcurve)
        .def_ro("degree", &PcurveData::degree)
        .def_ro("control_points", &PcurveData::control_points)
        .def_ro("knots", &PcurveData::knots)
        .def_ro("multiplicities", &PcurveData::multiplicities)
        .def_ro("weights", &PcurveData::weights)
        .def_ro("closed", &PcurveData::closed)
        .def_ro("start", &PcurveData::start)
        .def_ro("end", &PcurveData::end);

    nb::class_<AdvancedFaceData>(m, "AdvancedFaceData")
        .def_ro("u_degree", &AdvancedFaceData::u_degree)
        .def_ro("v_degree", &AdvancedFaceData::v_degree)
        .def_ro("poles", &AdvancedFaceData::poles)
        .def_ro("u_knots", &AdvancedFaceData::u_knots)
        .def_ro("v_knots", &AdvancedFaceData::v_knots)
        .def_ro("u_multiplicities", &AdvancedFaceData::u_multiplicities)
        .def_ro("v_multiplicities", &AdvancedFaceData::v_multiplicities)
        .def_ro("weights", &AdvancedFaceData::weights)
        .def_ro("u_closed", &AdvancedFaceData::u_closed)
        .def_ro("v_closed", &AdvancedFaceData::v_closed)
        .def_ro("bounds", &AdvancedFaceData::bounds);

    {
        namespace fd = adacpp::face_decompose;
        nb::class_<fd::Curve3dData>(m, "Curve3dData")
            .def_ro("type", &fd::Curve3dData::type)
            .def_ro("location", &fd::Curve3dData::location)
            .def_ro("direction", &fd::Curve3dData::direction)
            .def_ro("axis", &fd::Curve3dData::axis)
            .def_ro("x_direction", &fd::Curve3dData::x_direction)
            .def_ro("y_direction", &fd::Curve3dData::y_direction)
            .def_ro("radius", &fd::Curve3dData::radius)
            .def_ro("major_radius", &fd::Curve3dData::major_radius)
            .def_ro("minor_radius", &fd::Curve3dData::minor_radius)
            .def_ro("degree", &fd::Curve3dData::degree)
            .def_ro("poles", &fd::Curve3dData::poles)
            .def_ro("knots", &fd::Curve3dData::knots)
            .def_ro("multiplicities", &fd::Curve3dData::multiplicities)
            .def_ro("weights", &fd::Curve3dData::weights)
            .def_ro("closed", &fd::Curve3dData::closed)
            .def_ro("periodic", &fd::Curve3dData::periodic)
            .def_ro("approximated", &fd::Curve3dData::approximated);

        nb::class_<fd::Pcurve2dData>(m, "Pcurve2dData")
            .def_ro("degree", &fd::Pcurve2dData::degree)
            .def_ro("poles", &fd::Pcurve2dData::poles)
            .def_ro("knots", &fd::Pcurve2dData::knots)
            .def_ro("multiplicities", &fd::Pcurve2dData::multiplicities)
            .def_ro("weights", &fd::Pcurve2dData::weights)
            .def_ro("closed", &fd::Pcurve2dData::closed)
            .def_ro("periodic", &fd::Pcurve2dData::periodic);

        nb::class_<fd::DecomposedEdge>(m, "DecomposedEdge")
            .def_ro("start", &fd::DecomposedEdge::start)
            .def_ro("end", &fd::DecomposedEdge::end)
            .def_ro("curve", &fd::DecomposedEdge::curve)
            .def_ro("t_start", &fd::DecomposedEdge::t_start)
            .def_ro("t_end", &fd::DecomposedEdge::t_end)
            .def_ro("same_sense", &fd::DecomposedEdge::same_sense)
            .def_ro("degenerated", &fd::DecomposedEdge::degenerated)
            .def_ro("seam", &fd::DecomposedEdge::seam)
            .def_ro("has_pcurve", &fd::DecomposedEdge::has_pcurve)
            .def_ro("pcurve", &fd::DecomposedEdge::pcurve)
            .def_ro("pcurve_t_start", &fd::DecomposedEdge::pcurve_t_start)
            .def_ro("pcurve_t_end", &fd::DecomposedEdge::pcurve_t_end)
            .def_ro("pcurve_same_sense", &fd::DecomposedEdge::pcurve_same_sense);

        nb::class_<fd::SurfaceData>(m, "SurfaceData")
            .def_ro("type", &fd::SurfaceData::type)
            .def_ro("location", &fd::SurfaceData::location)
            .def_ro("axis", &fd::SurfaceData::axis)
            .def_ro("x_direction", &fd::SurfaceData::x_direction)
            .def_ro("y_direction", &fd::SurfaceData::y_direction)
            .def_ro("direct", &fd::SurfaceData::direct)
            .def_ro("radius", &fd::SurfaceData::radius)
            .def_ro("semi_angle", &fd::SurfaceData::semi_angle)
            .def_ro("major_radius", &fd::SurfaceData::major_radius)
            .def_ro("minor_radius", &fd::SurfaceData::minor_radius)
            .def_ro("u_degree", &fd::SurfaceData::u_degree)
            .def_ro("v_degree", &fd::SurfaceData::v_degree)
            .def_ro("poles", &fd::SurfaceData::poles)
            .def_ro("u_knots", &fd::SurfaceData::u_knots)
            .def_ro("v_knots", &fd::SurfaceData::v_knots)
            .def_ro("u_multiplicities", &fd::SurfaceData::u_multiplicities)
            .def_ro("v_multiplicities", &fd::SurfaceData::v_multiplicities)
            .def_ro("weights", &fd::SurfaceData::weights)
            .def_ro("u_closed", &fd::SurfaceData::u_closed)
            .def_ro("v_closed", &fd::SurfaceData::v_closed)
            .def_ro("u_periodic", &fd::SurfaceData::u_periodic)
            .def_ro("v_periodic", &fd::SurfaceData::v_periodic)
            .def_ro("converted", &fd::SurfaceData::converted);

        nb::class_<fd::DecomposedFace>(m, "DecomposedFace")
            .def_ro("surface", &fd::DecomposedFace::surface)
            .def_ro("same_sense", &fd::DecomposedFace::same_sense)
            .def_ro("wires", &fd::DecomposedFace::wires);
    }

    nb::class_<StepShapeData>(m, "StepShapeData")
        .def_ro("shape", &StepShapeData::shape)
        .def_ro("name", &StepShapeData::name)
        .def_ro("color", &StepShapeData::color)
        .def_ro("has_color", &StepShapeData::has_color)
        .def_ro("made_by", &StepShapeData::made_by)
        .def_ro("reason", &StepShapeData::reason);

    // Opaque handle: no readable attributes / methods. Callers obtain instances
    // via factory functions (make_box, ...) and pass them to consumers
    // (tessellate, ...). The C++-level shape data is unreachable from Python.
    nb::class_<ShapeHandle>(m, "ShapeHandle");

    m.def("make_box", &make_box_impl, "dx"_a, "dy"_a, "dz"_a, "Create a centered axis-aligned box ShapeHandle.");

    m.def("make_cylinder", &make_cylinder_impl, "radius"_a, "height"_a,
          "Create a cylinder ShapeHandle along +Z, base on the XY plane.");

    m.def("make_sphere", &make_sphere_impl, "radius"_a, "Create a sphere ShapeHandle centered at the origin.");

    m.def("tessellate", &tessellate_impl, "shape"_a, "linear_deflection"_a = -1.0,
          "Tessellate a shape into a triangle Mesh. "
          "linear_deflection<=0 selects a heuristic based on the shape's bbox.");

    m.def("tessellate_batch", &tessellate_batch_impl, "shapes"_a, "linear_deflection"_a = -1.0,
          "Tessellate many shapes into ONE combined Mesh in a single call, with a "
          "GroupReference per input shape (node_id=index, start/length=triangle-index "
          "range). Amortizes the per-call boundary cost and returns one zero-copy "
          "buffer. linear_deflection<=0 selects a per-shape bbox heuristic.");

    m.def("tessellate_stream", &tessellate_stream_impl, "buffer"_a, "pipeline"_a = "libtess2", "deflection"_a = 0.0,
          "angular_deg"_a = 20.0, "settings"_a = nb::dict(), "threads"_a = 1, "model_scale"_a = 0.0,
          "Decode an NGEOM stream buffer (adapy ada.geom, neutral schema) and tessellate "
          "every instance into ONE combined Mesh with a GroupReference per root "
          "(node_id = root index). pipeline: 'libtess2' (OCC-free) | 'occ' | 'cgal' | "
          "'hybrid' (ifcopenshell taxonomy kernels). angular_deg in degrees. settings: "
          "ifcopenshell ConversionSettings overrides for the taxonomy paths, e.g. "
          "{'no-wire-intersection-check': True, 'precision': 1e-3} — see ifc_taxonomy_settings().");

    // Phase 1 of the native streaming STEP->IFC writer (dap plan/v3/spec_native_streaming_ifc.md):
    // emit ONE solid's IFC4 advanced-B-rep SPF lines from ng:: (no ada.geom). Test/parity entry —
    // the full multi-threaded file writer is later phases.
    m.def(
        "step_emit_ifc_brep",
        [](const std::string &path, size_t index, long start_id) -> std::string {
            auto idx = adacpp::step::StreamIndex::from_file(path);
            adacpp::step::Resolver r(idx);
            r.build_metadata(idx.lists);
            const auto &roots = idx.lists.roots;
            if (index >= roots.size())
                return "";
            adacpp::ngeom::NgeomRoot root = r.resolve_root(roots[index]);
            std::string out;
            adacpp::ifc_emit::BrepEmitter em(start_id);
            std::string rep_type;
            if (!root.faces.empty())
                em.emit_bodies(out, root, rep_type);
            return out;
        },
        "path"_a, "index"_a = 0, "start_id"_a = 100,
        "Emit one solid's IFC4 IfcAdvancedBrep SPF lines (string) from the native NGEOM reader, or an "
        "IfcShellBasedSurfaceModel's if the file calls its shells open. "
        "Phase 1 test entry for the native STEP->IFC writer; returns '' if the solid was skipped.");

    // Phase 2: full single-threaded STEP->IFC file. Returns a dict with the losslessness audit
    // (solids_in/out, faces_in/out/dropped, drop_reasons, edge approximation counts).
    m.def(
        "stream_step_to_ifc",
        [](const std::string &in_path, const std::string &out_path, const std::string &schema, double deflection,
           double angular_deg, long max_solids, int num_threads) -> nb::dict {
            adacpp::ifc_emit::FileStats fs =
                (num_threads == 1) ? write_ifc_file_impl(in_path, out_path, schema, deflection, angular_deg, max_solids)
                                   : write_ifc_file_parallel_impl(in_path, out_path, schema, deflection, angular_deg,
                                                                  num_threads, max_solids);
            nb::dict d;
            d["solids_in"] = fs.solids_in;
            d["unit_scale"] = fs.unit_scale;
            d["solids_out"] = fs.solids_out;
            d["surfaces_out"] = fs.surfaces_out;
            d["faces_in"] = fs.geom.faces_in;
            d["faces_out"] = fs.geom.faces_out;
            d["faces_dropped"] = fs.geom.faces_dropped;
            d["edges_analytic"] = fs.geom.edges_analytic;
            d["edges_polyline_approx"] = fs.geom.edges_polyline_approx;
            d["edges_degenerate"] = fs.geom.edges_degenerate;
            nb::dict reasons;
            for (const auto &[k, v] : fs.geom.drop_reasons)
                reasons[k.c_str()] = v;
            d["drop_reasons"] = reasons;
            return d;
        },
        "in_path"_a, "out_path"_a, "schema"_a = "IFC4X3_ADD2", "deflection"_a = 2.0, "angular_deg"_a = 20.0,
        "max_solids"_a = 0, "num_threads"_a = 0,
        "Native STEP->IFC: write a full IFC file (header + spatial block + "
        "one IfcAdvancedBrep+proxy per solid). Returns the losslessness audit dict (solids_in/out, "
        "surfaces_out, faces_in/out/dropped, drop_reasons). schema: 'IFC4X3_ADD2' | 'IFC4'.\n\n"
        "The OPEN_SHELLs of a surface model are written as IfcOpenShells in an IfcShellBasedSurfaceModel, and "
        "surfaces_out counts the bodies that have any. One without a closed shell is no solid and counts in neither "
        "solids_in nor solids_out.");

    m.def(
        "blobs_to_ifc",
        [](const std::vector<nb::bytes> &blobs, const std::vector<std::array<float, 4>> &colors,
           const std::vector<std::vector<std::array<float, 16>>> &transforms,
           const std::vector<std::vector<std::vector<std::pair<int, std::string>>>> &paths, const std::string &out_path,
           const std::string &schema, double unit_scale) -> nb::dict {
            adacpp::ifc_emit::FileStats fs =
                blobs_to_ifc_impl(blobs, colors, transforms, paths, out_path, schema, unit_scale);
            nb::dict d;
            d["solids_in"] = fs.solids_in;
            d["solids_out"] = fs.solids_out;
            d["unit_scale"] = fs.unit_scale;
            d["faces_in"] = fs.geom.faces_in;
            d["faces_out"] = fs.geom.faces_out;
            d["faces_dropped"] = fs.geom.faces_dropped;
            nb::dict reasons;
            for (const auto &[k, v] : fs.geom.drop_reasons)
                reasons[k.c_str()] = v;
            d["drop_reasons"] = reasons;
            return d;
        },
        "blobs"_a, "colors"_a, "transforms"_a, "paths"_a, "out_path"_a, "schema"_a = "IFC4X3_ADD2",
        "unit_scale"_a = 1.0,
        "Native IFC writer from NGEOM blobs (the lazy ShapeStore form) + parallel per-shape metadata: "
        "colors (rgba; alpha<0 => none), transforms (per-shape 4x4 world placements), paths (per-shape "
        "instance_paths). Decodes each blob, re-attaches the metadata, and emits IfcAdvancedBrep + "
        "IfcStyledItem + spatial tree — the fully-native Assembly.to_ifc backend. Returns the audit dict.");

    // NGEOM record streams -> STEP / IFC: the ada-object-model export fast path (Genie-XML ->
    // step/ifc without the per-entity Python writers). Records are consumed lazily from any Python
    // iterable, one blob decoded + emitted + released at a time (bounded memory).
    m.def(
        "stream_ngeom_to_step",
        [](nb::iterable records, const std::string &out_path, double unit_scale, double deflection, double angular_deg,
           bool native_solids) -> nb::dict {
            const NgeomToStepStats fs =
                stream_ngeom_to_step_impl(records, out_path, unit_scale, deflection, angular_deg, native_solids);
            nb::dict d = ngeom_emit_stats_dict(fs);
            add_form_counts(d, fs);
            d["shell_notes"] = shell_notes_dict(fs.geom);
            return d;
        },
        "records"_a, "out_path"_a, "unit_scale"_a = 1.0, "deflection"_a = 2.0, "angular_deg"_a = 20.0,
        "native_solids"_a = false,
        "Native AP242 STEP writer from a stream of NGEOM records. Each record is a sequence "
        "(name, blob[, color_rgba[, transforms[, paths]]]): name (str|None) overrides the blob's root "
        "id; blob is one NGEOM buffer (adapy serialize_geometries); color_rgba is 4 floats (alpha<0 or "
        "None => no colour, else a STYLED_ITEM presentation colour); transforms is a list of 16-float "
        "column-major world placements (None/[] => one identity instance); paths is the per-instance "
        "assembly path ([(rep_id, name), ...] levels) emitted as a NEXT_ASSEMBLY_USAGE_OCCURRENCE "
        "tree. Multi-instance B-rep solids with rigid placements are written once as a shared "
        "prototype + per-placement NAUO/CDSR references (ADACPP_STEP_BAKE_INSTANCES=1 forces the "
        "all-baked form); everything else is baked per instance. Records may come from a generator — "
        "they are pulled lazily, so a 100k-solid model streams at bounded memory. unit_scale = metres "
        "per model unit (sets the header length unit). Returns the losslessness audit dict "
        "(solids_in/out, instances_out, solids_skipped, faces_in/out/dropped, drop_reasons, shell_notes). drop_reasons "
        "counts what is missing from the file; shell_notes, face sets that are written but whose shells do not "
        "close, as {'shell:open' | 'shell:edge-of-more-than-two-faces' | 'shell:faces-turned-against-each-other': "
        "count}, and as 'shell:nesting-unknown' solids of which a shell may be a cavity, but its faces don't tell, so "
        "that it is written as a solid of its own. Both are empty for a clean run. A record doesn't say whether its "
        "faces are a closed shell: they are written as a solid, and one that doesn't close is in shell_notes.\n\n"
        "An extrusion is written as its faces, a closed B-rep: planes, cylinders for arcs, surfaces of linear "
        "extrusion "
        "for ellipses, splines and arcs that the direction isn't square to. native_solids=True writes the definition "
        "instead, an EXTRUDED_AREA_SOLID over a polygon, if it has no voids and its placement is a rotation and a "
        "move; CAD kernels find no solid in that. not_brep counts the solids that are written as a definition, by its "
        "type, e.g. {'REVOLVED_AREA_SOLID': 1}: they are complete, but many readers open B-reps only. not_exact counts "
        "why extrusions aren't exact faces though these were asked for, e.g. {'extrusion:outlines-cross': 1} for one "
        "that crosses itself or its hole; and as 'extrusion:outlines-touch' those with a slit or a corner on a side, "
        "which have their faces, but may not pass as valid. 'outline-is-a-polygon' after 'extrusion:', 'revolve:', "
        "'sweep:' or 'boolean:' counts the solids, native ones too, of which an outline that is curved in the source "
        "is "
        "written as a polygon, whose corners are on the curve: the exact faces of an extrusion have the curve itself. "
        "A solid with two reasons counts under both.");

    m.def(
        "stream_ngeom_to_ifc",
        [](nb::iterable records, const std::string &out_path, const std::string &schema, double unit_scale,
           double deflection, double angular_deg, nb::object model, bool strict) -> nb::dict {
            std::vector<adacpp::ifc_product_emit::Issue> issues;
            if (model.is_none()) {
                nb::dict stats = ngeom_emit_stats_dict(
                    stream_ngeom_to_ifc_impl(records, out_path, schema, unit_scale, deflection, angular_deg));
                report_ifc_issues(stats, issues, nb::cast<long>(stats["solids_skipped"]), strict);
                return stats;
            }
            nb::dict stats = ngeom_emit_stats_dict(stream_ngeom_to_ifc_model_impl(
                records, out_path, schema, unit_scale, deflection, angular_deg, model, issues));
            report_ifc_issues(stats, issues, 0, strict);
            return stats;
        },
        "records"_a, "out_path"_a, "schema"_a = "IFC4X3_ADD2", "unit_scale"_a = 1.0, "deflection"_a = 2.0,
        "angular_deg"_a = 20.0, "model"_a = nb::none(), "strict"_a = false,
        "Native IFC writer from a stream of NGEOM records — the record-stream sibling of blobs_to_ifc "
        "(same record shape as stream_ngeom_to_step). Decodes each blob and emits the analytic IFC "
        "solid (IfcAdvancedBrep / IfcExtrudedAreaSolid / ...) + IfcStyledItem colour + the "
        "IfcSpatialZone tree from the record paths; multi-instance solids share geometry via "
        "IfcMappedItem. Records are pulled lazily (generator-friendly, bounded memory). schema: "
        "'IFC4X3_ADD2' | 'IFC4'. Returns the losslessness audit dict. A record's optional sixth "
        "element is a MEMBER description (dict): such a record is written as that structural member "
        "-- IfcBeam / IfcPlate / ... with its axis, profile (arcs kept, profile properties), "
        "half-space cuts as IfcBooleanClippingResult, material and property sets -- and its blob is "
        "only the fallback (it may be empty). See ifc_member_records_version.\n\n"
        "model (dict, ifc_writer_records_version() >= 1): the full model writer -- project (name, "
        "GUID), owner history, length/area/volume/angle units, Body/Axis/Box subcontexts, real spatial "
        "structure (model['spatial']: IfcSite / IfcBuilding / IfcBuildingStorey / IfcSpace / any "
        "container class, with GUID, placement, property sets), groups and systems, types and "
        "relationships; each record's sixth element is then a PRODUCT description of any class with "
        "the caller's GUID, material, property/quantity sets, openings and ports, its body the blob "
        "or a profile (extrusion, tapered extrusion, sweep, revolve). Field reference: "
        "docs/ifc_writer_records.md. strict: raise RuntimeError when anything could not be written; "
        "otherwise a RuntimeWarning is issued and the audit dict lists it under 'skipped'.");
    m.def(
        "ifc_member_records_version", []() { return 1; },
        "Version of the member description stream_ngeom_to_ifc reads as a record's sixth element. A "
        "build without this function ignores that element (and needs a blob). Bumped when the "
        "description's meaning changes; adding a key does not need a bump.");
    m.def(
        "ifc_writer_records_version", []() { return 4; },
        "Version of the full IFC writer stream_ngeom_to_ifc offers: 0 (absent) = no `model` argument; "
        "1 = `model` (project, owner history, spatial structure, groups/systems, types, relations), "
        "generic product descriptions (any class, caller GUIDs, material, psets/qsets, openings, "
        "ports, axis), tapered extrusion (extrusion.end_profile), sweep and revolve bodies, and the "
        "strict / warn report of what was not written; 2 = members' material through "
        "IfcMaterialProfileSetUsage (material_profile), parametric profiles of any IfcProfileDef class "
        "(profile kind 'parametric'), profiles shared by key, and a tapered extrusion's end profile as "
        "an IfcDerivedProfileDef of its start where it is one scaled; 3 = product bodies as CSG "
        "primitives and tessellated face sets ('items'), mapped copies of another product's body "
        "('mapped_items': IfcMappedItem / IfcRepresentationMap), and TRI_MESH blobs as "
        "IfcTriangulatedFaceSet; 4 = ENTITY values ({'ifc_class', 'attributes'} trees, and "
        "{'type', 'value'} for selects) for any attribute of any entity -- curves (trimmed circles, "
        "ellipses, composite and alignment curves) in profiles, axes and sweep directrices, "
        "IfcGrid axes ('grid_axes'), any representation item ('items' kind 'entity'), wire bodies "
        "('items' kind 'curve'), half-space 'cuts' on any solid body, model['materials'] written "
        "whether used or not, and the schema queries ifc_schema_entity / ifc_schema_enum. See "
        "docs/ifc_writer_records.md.");
    m.def(
        "ifc_schema_entity",
        [](const std::string &schema, const std::string &name) -> nb::object {
            const adacpp::ifc_schema::Schema &s = adacpp::ifc_schema::Schema::get(schema);
            const adacpp::ifc_schema::EntityDef *e = s.find(name);
            if (!e)
                return nb::none();
            nb::dict d;
            d["name"] = e->name;
            d["abstract"] = e->abstract;
            d["supertype"] = e->super.empty() ? nb::none() : nb::cast(e->super);
            nb::list sup;
            for (const adacpp::ifc_schema::EntityDef *p = e->super.empty() ? nullptr : s.find(e->super); p;
                 p = p->super.empty() ? nullptr : s.find(p->super))
                sup.append(p->name);
            d["supertypes"] = sup;
            d["is_product"] = s.is_a(e->name, "IfcProduct");
            d["is_element"] = s.is_a(e->name, "IfcElement");
            d["is_spatial"] = s.is_a(e->name, "IfcSpatialElement");
            nb::list attrs;
            nb::object predefined = nb::none();
            for (const adacpp::ifc_schema::AttrDef &a : e->attrs) {
                nb::dict ad;
                ad["name"] = a.name;
                ad["kind"] = a.kind;
                ad["optional"] = a.optional;
                ad["derived"] = a.derived;
                ad["ref_type"] = a.ref_type.empty() ? nb::none() : nb::cast(a.ref_type);
                attrs.append(ad);
                if (a.name == "PredefinedType" && !a.derived && a.kind.size() > 1 && a.kind[0] == 'E')
                    if (const auto *items = s.enum_items(a.kind.substr(1)))
                        predefined = nb::cast(*items);
            }
            d["attributes"] = attrs;
            d["predefined_items"] = predefined;
            return d;
        },
        "schema"_a, "name"_a,
        "An entity of the IFC schema the native writer uses ('IFC4' | 'IFC4X3_ADD2'), or None: name, "
        "abstract, supertype(s), is_product / is_element / is_spatial, attributes (name, kind, "
        "optional, derived, ref_type) and the items of its PredefinedType enumeration (None without "
        "one). Lets a caller choose a class / predefined type the way it would with ifcopenshell's "
        "schema, without ifcopenshell (e.g. in the browser).");
    m.def(
        "ifc_schema_enum",
        [](const std::string &schema, const std::string &name) -> nb::object {
            const adacpp::ifc_schema::Schema &s = adacpp::ifc_schema::Schema::get(schema);
            for (const auto &[k, items] : s.enums())
                if (adacpp::ifc_member_emit::upper(k) == adacpp::ifc_member_emit::upper(name))
                    return nb::cast(items);
            return nb::none();
        },
        "schema"_a, "name"_a, "The items of an IFC enumeration ('IfcPumpTypeEnum') in the schema, or None.");

    m.def(
        "ngeom_mesh_record_tags",
        []() {
            namespace t = adacpp::ngeom::tag;
            return std::vector<int>{
                t::EXTRUDED_AREA_SOLID,   t::REVOLVED_AREA_SOLID, t::BOOLEAN_RESULT,     t::SPHERE_SOLID,
                t::FIXED_REF_SWEPT_SOLID, t::FACE_SURFACE,        t::CONNECTED_FACE_SET, t::TRI_MESH};
        },
        "The NGEOM root record tags stream_ngeom_to_glb / stream_ngeom_to_mesh / tessellate_stream draw. "
        "A caller asks before sending a kind an older build would skip (TRI_MESH: a body that is "
        "already triangles).");

    m.def("stream_ngeom_to_glb", &stream_ngeom_to_glb_impl, "records"_a, "out_path"_a, "deflection"_a = 0.0,
          "angular_deg"_a = 20.0, "num_threads"_a = 0, "meshopt"_a = true, "model_scale"_a = 0.0,
          "pipeline"_a = "libtess2", "pin_boundary"_a = true, "unit_scale"_a = 1.0,
          "Native GLB writer from a stream of NGEOM records (same record shape + lazy pull as "
          "stream_ngeom_to_step). Decodes each blob, tessellates it on a worker pool (num_threads=0 = "
          "cgroup-aware auto; pipeline: 'libtess2' default / 'cdt'), bakes each instance's world "
          "placement + colour and writes the merge-by-colour GLB matching the adapy viewer's structure "
          "(per-solid draw ranges + assembly paths from the records; meshopt=True bakes "
          "EXT_meshopt_compression inline). unit_scale = metres per model unit — positions and "
          "instance translations are scaled so the GLB is always metres. model_scale > 0 enables "
          "model-relative adaptive tessellation density. Deterministic: output bytes depend only on "
          "the records and knobs, never on thread count or scheduling. Returns the audit dict "
          "(solids_in/out/skipped, instances_out, triangles, faces_total/dropped/suspect, "
          "drop_reasons — the [GEOMHEALTH-JSON] counters).");

    m.def("stream_ngeom_to_mesh", &stream_ngeom_to_mesh_impl, "records"_a, "out_path"_a, "fmt"_a, "deflection"_a = 0.0,
          "angular_deg"_a = 20.0, "num_threads"_a = 0, "model_scale"_a = 0.0, "pipeline"_a = "libtess2",
          "pin_boundary"_a = true, "unit_scale"_a = 1.0,
          "Native binary-STL / welded-OBJ writer from a stream of NGEOM records (same record shape + "
          "lazy pull as stream_ngeom_to_step; fmt: 'stl' | 'obj'). Tessellates on a worker pool and "
          "bakes each instance's world placement straight into the mesh file — no Python scene, no "
          "whole-model buffer. unit_scale = metres per model unit (output is always metres). "
          "Deterministic: output bytes depend only on the records and knobs, never on thread count. "
          "Returns the same audit dict as stream_ngeom_to_glb. "
          "Digits: OBJ corners are placed in double and written with at least 10 significant digits and at least 6 "
          "decimals (at most 15), never with an exponent; a corner that is not a finite number raises RuntimeError. "
          "Limits: points far away in the record itself, not by their placement, are meshed in 32-bit floats "
          "(corners off by up to 0.5 mm at 10 km, 4 mm at 100 km); placements are stored in 32-bit floats "
          "too, so a body as a whole may be moved by up to 4 mm at 100 km and 31 mm at 1,000 km; binary STL holds "
          "32-bit floats by its format.");

    m.def(
        "ngeom_to_ifc_body_spf",
        [](nb::bytes blob, long first_id, double deflection, double angular_deg) -> nb::tuple {
            return ngeom_to_ifc_body_spf_impl(blob, first_id, deflection, angular_deg);
        },
        "blob"_a, "first_id"_a, "deflection"_a = 2.0, "angular_deg"_a = 20.0,
        "Emit ONE NGEOM blob's IFC geometry-body entity graph as an SPF text fragment (no "
        "header/product/spatial entities), numbering entities from first_id. Returns (spf_text, "
        "next_id, body_item_id, rep_type) where body_item_id is the top representation item (the "
        "IfcAdvancedBrep / analytic solid) and rep_type the matching "
        "IfcShapeRepresentation.RepresentationType. body_item_id == 0 (unrepresentable root or any "
        "dropped face) means: discard spf_text and fall back — a partial body is never returned. "
        "The blob must hold exactly one root. The fragment is schema-invariant (IFC4 / IFC4X3). "
        "Used by adapy's streaming IFC writer to keep TYPED products (IfcPlate/IfcBeam wrappers "
        "hand-authored in Python) while the heavy B-rep body graph is emitted at C++ speed.");

    // Native parallel STEP->STEP (AP242). Re-export the analytic B-rep per solid, instances baked,
    // round-trip-lossless. Returns the same losslessness audit dict.
    m.def(
        "stream_step_to_step",
        [](const std::string &in_path, const std::string &out_path, double deflection, double angular_deg,
           long max_solids, int num_threads, bool native_solids) -> nb::dict {
            const StepToStepStats fs = write_step_file_impl(in_path, out_path, deflection, angular_deg, num_threads,
                                                            max_solids, native_solids);
            nb::dict d;
            d["solids_in"] = fs.solids_in;
            d["solids_out"] = fs.solids_out;
            d["surfaces_out"] = fs.surfaces_out;
            d["instances_out"] = fs.instances_out;
            d["unit_scale"] = fs.unit_scale;
            d["faces_in"] = fs.geom.faces_in;
            d["faces_out"] = fs.geom.faces_out;
            d["faces_dropped"] = fs.geom.faces_dropped;
            d["edges_analytic"] = fs.geom.edges_analytic;
            d["edges_polyline_approx"] = fs.geom.edges_polyline_approx;
            d["edges_degenerate"] = fs.geom.edges_degenerate;
            nb::dict reasons;
            for (const auto &[k, v] : fs.geom.drop_reasons)
                reasons[k.c_str()] = v;
            d["drop_reasons"] = reasons;
            d["shell_notes"] = shell_notes_dict(fs.geom);
            nb::dict not_kept;
            for (const auto &[type, n] : fs.not_kept)
                not_kept[type.c_str()] = n;
            d["not_kept"] = not_kept;
            add_form_counts(d, fs);
            return d;
        },
        "in_path"_a, "out_path"_a, "deflection"_a = 2.0, "angular_deg"_a = 20.0, "max_solids"_a = 0,
        "num_threads"_a = 0, "native_solids"_a = false,
        "Native parallel STEP->STEP (AP242), no OCC: each solid's analytic B-rep is written once, in the coordinates "
        "of its product, with the products, links and placements of the source above it: a part or an assembly that is "
        "used several times stays shared, and so does a solid that mapped items place. A size or a mirror image, which "
        "a placement can't have, is written into the solid, once for each that is used. Kept: the id, name and "
        "description of a product, those and the reference "
        "designator of a link, the name of a solid, and the surface colour and transparency of a solid and of a "
        "single face. A solid in no product gets one of its own, with its name, or its record number if it has "
        "none.\n\n"
        "Read are B-reps, extrusions and revolved solids over a face or a bounded surface in a plane, or over a "
        "profile "
        "definition with a position, round bars along a polyline, spheres, and booleans and CSG solids of these. An "
        "extrusion is written as its exact faces, in which CAD kernels find a solid; native_solids, not_brep and "
        "not_exact are as in stream_ngeom_to_step.\n\n"
        "Returns the losslessness audit dict (instances_out = placed occurrences). shell_notes is as in "
        "stream_ngeom_to_step.\n"
        "The OPEN_SHELLs of a surface model stay that, in a SHELL_BASED_SURFACE_MODEL, and surfaces_out counts the "
        "bodies that have any. One without a closed shell is no solid and counts in neither solids_in nor solids_out. "
        "A shell that the file calls closed is written as a solid, also if it doesn't close: see shell_notes.\n"
        "drop_reasons counts solids and parts of solids. Each solid that is left out has one reason there, whatever "
        "its "
        "type, and counts in solids_in: 'not-read:<type>' for a type that isn't read, also one that this library "
        "doesn't "
        "know, "
        "'extrusion:area-not-flat' "
        "and the like for a form of it that isn't read, 'not-placed:<type>' for an occurrence whose place can't be "
        "read, "
        "by the type of the record at fault, and 'circular-reference:<type>' for one that leads back to itself. "
        "'too-many-pieces:outline' or ':faces' is a solid whose outline or shell has the same records again and again, "
        "and 'nested-too-deep:outline', ':curve' or ':shell' one of records in each other at too many levels. A "
        "solid "
        "counts once in each product, and once for each time that mapped items place it. So solids_in is solids_out "
        "and these reasons together. A solid "
        "that is written but lacks faces counts in solids_out, and has a reason for each of these faces as well "
        "('face:no-bounds', 'surface:null', ...).\n"
        "not_kept counts what is no solid, by entity type: PRODUCT and NEXT_ASSEMBLY_USAGE_OCCURRENCE (no solid below "
        "them, or a link in a circle), STYLED_ITEM (on anything but a written solid or face, without a colour, or a "
        "second style of the same item), layers, invisibility, colours that differ between the occurrences of a solid, "
        "properties, dimensions, "
        "tolerances, annotations, documents, approvals, features (SHAPE_ASPECT and its subtypes), presentation areas "
        "and "
        "draughting models, and every point, curve, wire frame, surface, mesh without a volume and value that a "
        "representation lists or that looks like such an item. An item whose type and form don't tell what it is "
        "counts "
        "as a solid. What a written solid consists of isn't counted, nor placements, nor the values of a property that "
        "is "
        "counted. A complex record counts under the names of its parts, joined by '+'. With max_solids, types that "
        "aren't "
        "read are not looked for.\n"
        "Never kept, and not counted: the header of the file (author, time, ...), the names of faces, edges and "
        "surfaces, versions and categories of products, the units (the file has one length unit, that of the first "
        "representation, and radians) and the stated uncertainty.\n\n"
        "ADACPP_STEP_BAKE_INSTANCES=1 writes a solid for each placement instead, in world coordinates, with its "
        "colours and without the products.");

    // Cross-format parity in ONE parse (the fan-out of stream_step_to_ifc + stream_step_to_step):
    // resolve each root once, run both emitters, count what each format preserves — no file output.
    m.def(
        "step_parity",
        [](const std::string &in_path, double deflection, double angular_deg, long max_solids,
           int num_threads) -> nb::dict {
            long solids_in = 0, total_instances = 0;
            double unit_scale = 1.0;
            ParityFormat ifc_fmt, step_fmt;
            step_parity_impl(in_path, deflection, angular_deg, num_threads, max_solids, solids_in, total_instances,
                             unit_scale, ifc_fmt, step_fmt);
            auto fmt_dict = [](const ParityFormat &f) {
                nb::dict d;
                d["solids_out"] = f.solids_out;
                d["surfaces_out"] = f.surfaces_out;
                d["instances"] = f.instances;
                d["faces_in"] = f.geom.faces_in;
                d["faces_out"] = f.geom.faces_out;
                d["faces_dropped"] = f.geom.faces_dropped;
                nb::dict reasons;
                for (const auto &[k, v] : f.geom.drop_reasons)
                    reasons[k.c_str()] = v;
                d["drop_reasons"] = reasons;
                return d;
            };
            nb::dict d;
            d["solids_in"] = solids_in;
            d["total_instances"] = total_instances; // source placed-instance count == the parity baseline
            d["unit_scale"] = unit_scale;
            d["ifc"] = fmt_dict(ifc_fmt);
            nb::dict step = fmt_dict(step_fmt);
            step["shell_notes"] = shell_notes_dict(step_fmt.geom);
            d["step"] = step;
            return d;
        },
        "in_path"_a, "deflection"_a = 2.0, "angular_deg"_a = 20.0, "max_solids"_a = 0, "num_threads"_a = 0,
        "Cross-format STEP parity in a single native parse: resolve every root once and run both the "
        "STEP->IFC and STEP->STEP emitters over it, returning {solids_in, unit_scale, ifc:{...}, step:{...}} "
        "where each format dict is {solids_out, surfaces_out, instances, faces_in, faces_out, faces_dropped, "
        "drop_reasons}, "
        "and shell_notes for step (see stream_ngeom_to_step). "
        "No output file is written — the fan-out of stream_step_to_ifc + stream_step_to_step for the parity "
        "check, so the expensive per-solid resolve is shared and nothing is serialised to disk.");

    // Native IFC->STEP (AP242): read an IFC advanced-B-rep file -> ng:: -> STEP, no OCC.
    m.def(
        "stream_ifc_to_step",
        [](const std::string &in_path, const std::string &out_path, double deflection, double angular_deg,
           long max_solids, bool native_solids) -> nb::dict {
            const adacpp::brep_convert::IfcToStepStats fs =
                write_ifc_to_step_impl(in_path, out_path, deflection, angular_deg, max_solids, native_solids);
            nb::dict d;
            d["solids_in"] = fs.solids_in;
            d["solids_out"] = fs.solids_out;
            d["surfaces_out"] = fs.surfaces_out;
            d["products_total"] = fs.products_total;
            d["products_skipped"] = fs.products_skipped;
            d["unit_scale"] = fs.unit_scale;
            d["faces_in"] = fs.geom.faces_in;
            d["faces_out"] = fs.geom.faces_out;
            d["faces_dropped"] = fs.geom.faces_dropped;
            d["edges_analytic"] = fs.geom.edges_analytic;
            d["edges_polyline_approx"] = fs.geom.edges_polyline_approx;
            d["edges_degenerate"] = fs.geom.edges_degenerate;
            nb::dict reasons;
            for (const auto &[k, v] : fs.geom.drop_reasons)
                reasons[k.c_str()] = v;
            d["drop_reasons"] = reasons;
            d["shell_notes"] = shell_notes_dict(fs.geom);
            nb::dict not_kept;
            for (const auto &[type, n] : fs.not_kept)
                not_kept[type.c_str()] = n;
            d["not_kept"] = not_kept;
            add_form_counts(d, fs);
            return d;
        },
        "in_path"_a, "out_path"_a, "deflection"_a = 2.0, "angular_deg"_a = 20.0, "max_solids"_a = 0,
        "native_solids"_a = false,
        "Native IFC->STEP (AP242): read an IFC advanced-B-rep file (IfcAdvancedBrep + analytic "
        "surfaces/curves + IfcMappedItem instancing) and re-export as STEP MANIFOLD_SOLID_BREP parts with their "
        "colours, no OCC. An extrusion becomes a B-rep too, with its exact faces, other solids keep their "
        "definition. Returns the losslessness audit dict (shell_notes as in stream_ngeom_to_step). not_brep counts the "
        "solids that are written as a definition, by its type, e.g. {'EXTRUDED_AREA_SOLID': 1}: they are complete, "
        "but many readers open B-reps only. native_solids and not_exact are as in stream_ngeom_to_step; "
        "'extrusion:radius-too-large' is one with a radius, and 'extrusion:slope-too-steep' one with a slope, that the "
        "other sizes of its profile leave no room for, written with one that fits. not_kept "
        "counts what isn't geometry and is missing, by type, e.g. "
        "{'IFCSTYLEDITEM': 1} for a second colour in one product.\n\n"
        "An IfcOpenShell is written as an OPEN_SHELL in a SHELL_BASED_SURFACE_MODEL. So are faces that the file calls "
        "neither open nor closed, where they don't close: those of an IfcFaceBasedSurfaceModel, and of a tessellated "
        "face set unless Closed is .T.; where they close, they are a solid. surfaces_out counts the products with "
        "such a surface. One without a solid counts in neither solids_in nor solids_out. A shell that the file calls "
        "closed is written as a solid, also if it doesn't close: see shell_notes.");

    m.def("stream_step_to_meshes", &stream_step_to_meshes_impl, "path"_a, "pipeline"_a = "libtess2",
          "deflection"_a = 0.0, "angular_deg"_a = 20.0,
          "Read a STEP file with the native C++ reader (no OCC, no Python) and tessellate every "
          "solid into ONE combined Mesh with a GroupReference per root (node_id = root index). The "
          "fully-native counterpart of tessellate_stream. pipeline: 'libtess2' is the only kernel "
          "wired for this path. angular_deg in degrees.");

    m.def("stream_step_to_glb", &stream_step_to_glb_impl, "in_path"_a, "out_path"_a, "deflection"_a = 0.0,
          "angular_deg"_a = 20.0, "num_threads"_a = 0, "meshopt"_a = true, "model_scale"_a = 0.0,
          "face_regions"_a = false, "pipeline"_a = "libtess2", "pin_boundary"_a = true,
          "Native STEP -> GLB file: stream the .stp with the native reader (offset index + per-statement "
          "pread, bounded memory), tessellate each solid across num_threads worker threads (0 = auto = "
          "hardware_concurrency clamped to the cgroup cpu quota), each owning a spill lane joined at the "
          "end, bake world transform(s) + "
          "colour, and write a merge-by-colour GLB matching the adapy viewer's structure. meshopt=true "
          "(default) bakes EXT_meshopt_compression inline (no Python re-pack). Returns the number of "
          "solids written (raises RuntimeError, with the reason, on an unreadable input, an unwritable output or an "
          "unknown pipeline name). angular_deg in "
          "degrees. pipeline selects the tessellation track by name (see tess_tracks(); '' / 'libtess2' "
          "= default, 'cdt' = watertight); pin_boundary is a libtess2-track option. The threaded core "
          "has taken both since the track vocabulary landed — this binding simply never forwarded them, "
          "so every native conversion silently ran libtess2 no matter what the caller selected.");

    m.def(
        "stream_ifc_to_glb", &stream_ifc_to_glb_impl, "in_path"_a, "out_path"_a, "deflection"_a = 0.0,
        "angular_deg"_a = 20.0, "meshopt"_a = true, "model_scale"_a = 0.0, "num_threads"_a = 0,
        "pipeline"_a = "libtess2", "face_regions"_a = false, "pin_boundary"_a = true,
        "include_guids"_a = std::vector<std::string>{},
        "Native IFC -> GLB file (no ifcopenshell, no OCC): IfcResolver resolves each product's "
        "geometry + presentation colour + spatial-structure path, tessellates, baked to "
        "metres into a merge-by-colour GLB matching the viewer. LPT-ordered across num_threads "
        "workers (0=cgroup-aware auto); curve-only bodies (alignment axes) skipped. Returns products "
        "written (raises RuntimeError, with the reason, on an error or an unknown pipeline name). pipeline selects the "
        "tessellation track by name (see tess_tracks(); '' / 'libtess2' = default, 'cdt' = "
        "watertight); face_regions bakes per-face clickable regions into scenes[0].extras; "
        "pin_boundary is a libtess2-track option. Same three knobs as stream_step_to_glb and the "
        "same meanings — both feed the same neutral tessellator and the same GLB writer, so none "
        "of them was ever STEP-specific. include_guids streams only the products whose IFC "
        "GlobalId is in the sequence ([] = every product, so existing callers are unchanged): it "
        "builds one branch of a spatial tree without slicing a subset file first. GlobalIds that "
        "match no body (containers, curve-only axes, ids absent from the file) are reported on "
        "stderr and skipped; a filter matching NOTHING raises RuntimeError rather than writing an empty "
        "GLB as if it had succeeded. Products whose body tessellates to nothing are named on "
        "stderr ([IFC-DROPPED]) and in last_stream_ifc_to_glb_report().");

    m.def(
        "last_stream_ifc_to_glb_report",
        []() {
            adacpp::IfcGlbReport r = adacpp::last_ifc_glb_report();
            nb::dict d;
            d["total"] = r.total;
            d["written"] = r.written;
            d["curve_only"] = r.curve_only;
            nb::list dropped;
            for (const auto &p : r.dropped) {
                nb::dict e;
                e["id"] = p.id;
                e["guid"] = p.guid;
                e["name"] = p.name;
                e["type"] = p.type;
                dropped.append(e);
            }
            d["dropped"] = dropped;
            d["incomplete"] = r.incomplete_rows(); // written, but short of a part: (id, guid, name, type, reason)
            return d;
        },
        "Accounting of the last stream_ifc_to_glb in this process: total products attempted, written, "
        "curve_only (left out by design) and dropped ([{id, guid, name, type}] -- bodies that "
        "tessellated to nothing, e.g. a failed boolean). total == written + curve_only + len(dropped). "
        "incomplete lists the written products that lost a part of their body the reader has no form for, as "
        "(id, guid, name, type, reason).");

    m.def("stream_step_to_mesh", &stream_step_to_mesh_impl, "in_path"_a, "out_path"_a, "fmt"_a, "deflection"_a = 2.0,
          "angular_deg"_a = 20.0, "num_threads"_a = 0, "model_scale"_a = 0.0,
          "Native STEP -> STL/OBJ file: the SAME native reader + parallel tessellation as "
          "stream_step_to_glb, but bakes each instance's world placement and streams triangles straight "
          "to a binary STL (fmt='stl') or Wavefront OBJ (fmt='obj'). Bounded memory; no Python round-trip. "
          "Returns the triangle count (raises RuntimeError on an I/O error, ValueError for another fmt). "
          "angular_deg in degrees. "
          "Digits: OBJ corners are placed in double and written with at least 10 significant digits and at least 6 "
          "decimals (at most 15), never with an exponent; a corner that is not a finite number raises RuntimeError. "
          "Limits: points far away in the file itself, not by their placement, are meshed in 32-bit floats "
          "(corners off by up to 0.5 mm at 10 km, 4 mm at 100 km); placements are stored in 32-bit floats "
          "too, so a body as a whole may be moved by up to 4 mm at 100 km and 31 mm at 1,000 km; binary STL holds "
          "32-bit floats by its format.");

#ifndef __EMSCRIPTEN__
    m.def("glb_diff", &glb_diff_impl, "scene_path"_a, "ref_path"_a, "mode"_a = "nameThenCentroid", "tol"_a = 1e-3,
          "overlay_rgba"_a = 0xD50000FFu,
          "Diff two GLB FILES (paths, so big GLBs never copy through Python bytes): summarise each one "
          "model at a time (never both, geometry not retained), match by mode "
          "('byName'|'byGuid'|'byCentroid'|'byProperty'|'nameThenCentroid'), and return "
          "{ops:[(node_id,status)], removed:[node_id], added:[node_id], counts:{...}, overlay:bytes}. "
          "status 0=unchanged 1=added 2=removed 3=modified; overlay is a red GLB of the ref-only geometry. "
          "Handles EXT_meshopt_compression (the viewer GLB format).");
#endif // __EMSCRIPTEN__

    m.def("stream_step_to_glb_st", &stream_step_to_glb_st_impl, "in_path"_a, "out_path"_a, "deflection"_a = 2.0,
          "angular_deg"_a = 20.0, "meshopt"_a = false,
          "Single-threaded, mmap-free STEP -> GLB (the no-pyodide wasm/OPFS core, callable natively as a "
          "parity oracle): from_file_pread scan + serial resolve/tessellate/spill + merge, NO std::thread "
          "and NO mmap. Returns the triangle count (raises RuntimeError on an I/O error).");

    m.def("stream_step_to_ngeom", &stream_step_to_ngeom_impl, "path"_a,
          "Read a STEP file with the native C++ reader (no OCC, no Python) and return "
          "(ngeom_buffer, [StepRootMeta]): the resolved geometry re-encoded to ONE NGEOM buffer "
          "(decode with the adapy deserializer into ada.geom.Geometry) plus per-root metadata — "
          "id, colour, per-instance world transforms, and assembly paths — parallel to the "
          "buffer's roots. The geometry sibling of stream_step_to_meshes for the from_step "
          "hydrate path (ada.geom.Geometry + assembly part hierarchy).");

    nb::class_<StepNgeomStream>(m, "StepNgeomStream")
        .def(nb::init<const std::string &>(), "path"_a,
             "Streaming NGEOM emitter: iterate to get (one-solid NGEOM buffer, StepRootMeta) per solid, "
             "with bounded memory (offset index + one solid) — the from_step hydrate path's large-file "
             "counterpart to stream_step_to_ngeom (which full-parses).")
        .def("__iter__", [](nb::object self) { return self; })
        .def("__next__", &StepNgeomStream::next)
        .def_prop_ro("_cache_buckets", &StepNgeomStream::cache_buckets,
                     "Buckets the reader's per-solid caches have now: what emptying them after the next solid costs.");

    nb::class_<IfcNgeomStream>(m, "IfcNgeomStream")
        .def(nb::init<const std::string &>(), "path"_a,
             "Streaming per-product IFC -> NGEOM (dep-free: no ifcopenshell, no OCC). Iterate to get "
             "(one-root NGEOM buffer, StepRootMeta) per product with bounded memory; meta.guid is the "
             "product GlobalId. Geometry is in FILE units — apply .unit_scale (metres per unit). "
             "Unrepresentable products (tessellated/mixed reps) are skipped and counted in "
             ".products_skipped. v1 carries no colour and no spatial hierarchy.")
        .def("__iter__", [](nb::object self) { return self; })
        .def("__next__", &IfcNgeomStream::next)
        .def_prop_ro("_cache_buckets", &IfcNgeomStream::cache_buckets,
                     "Buckets the reader's per-product caches have now: what emptying them after the next one costs.")
        .def_prop_ro("unit_scale", &IfcNgeomStream::unit_scale)
        .def_prop_ro("products_total", &IfcNgeomStream::products_total)
        .def_prop_ro("products_skipped", &IfcNgeomStream::products_skipped);

    nb::class_<IfcMemberScan>(m, "IfcMemberScan")
        .def(nb::init<const std::string &>(), "path"_a,
             "What an IFC file says its products ARE -- one pass, no tessellation and no "
             "ifcopenshell. ITERATE to get one dict per product: id, guid, name, ifc_class, "
             "the reference axis as p1/p2 (WORLD coordinates in METRES, or None where the file "
             "states none), the swept profile's name and type, the extrusion depth, and the world "
             "placement as a 16-float column-major matrix. This is the half a consumer without a "
             "kernel can use -- a clash check, a quantity take-off, a tree walk -- and it is the "
             "same answer in the browser through the wasm build as on a worker.")
        .def("__iter__", [](nb::object self) { return self; })
        .def("__next__", &IfcMemberScan::next)
        .def_prop_ro("unit_scale", &IfcMemberScan::unit_scale)
        .def_prop_ro("products_total", &IfcMemberScan::products_total);

    m.def("find_beam_joints", &find_beam_joints_py, "members"_a,
          "out_of_plane_tol"_a = adacpp::clash::DEFAULT_OUT_OF_PLANE_TOL,
          "point_tol"_a = adacpp::clash::DEFAULT_POINT_TOL,
          "Beam-to-beam JOINTS among `members`, each a tuple (name, guid, p1, p2, reach, section). "
          "One joint per CONTACT POINT rather than per pair: three beams meeting at a node are one "
          "joint with three members, which is what a connection spec is written against. Returns a "
          "list of dicts with the member INDICES, the centre, the angle and the type key. The same "
          "compiled pass runs in the browser (embind), so a joint found in one place is the same "
          "joint -- and the same id -- in the other.");

    m.def("scan_ifc_members_to_jsonl", &scan_ifc_members_to_jsonl_impl, "ifc_path"_a, "out_path"_a,
          "The same scan as `IfcMemberScan`, written to a file as JSONL -- one JSON object per "
          "member, after a header line naming the schema and the source's unit scale. Returns the "
          "number of members written (raises RuntimeError if the output cannot be opened). This is the form the "
          "BROWSER gets (embind `scanMembers`), "
          "exposed here too so the two builds can be held to the same bytes and so a server can "
          "hand a client a scan it has already done.");

    m.def("_step_shape_list", &step_shape_list_impl, "data"_a,
          "Test hook: the entries read_step_shapes gives, as the native STEP reader lists them.");
    m.def("_step_shapes_native", &step_shapes_native_impl, "data"_a,
          "Test hook: why the native reader leaves a file to OCCT's, and its shapes, without asking that one.");
    m.def("_step_index_parity", &step_index_parity_impl, "path"_a,
          "Debug: build the STEP offset index via mmap scan and via the wasm-safe pread scan, returning "
          "a dict of per-field equality (ids/offs/roots/units/styled/absr/srr/cdsr/sdr).");

    m.def("triangulate_polygon", &triangulate_polygon_impl, "loops"_a,
          "triangulate_polygon(loops) -> tuple[numpy.ndarray, numpy.ndarray]\n\n"
          "Constrained-Delaunay triangulation of a planar polygon with holes (detria).\n\n"
          "loops: sequence of (n_i, 2) array-likes; loops[0] is the outer boundary, further loops are\n"
          "holes. Winding is irrelevant and loops are implicitly closed (a repeated first point at the\n"
          "end is tolerated and dropped).\n\n"
          "Returns (verts, tris): verts (m, 2) float64 is exactly the input vertices in input order\n"
          "(loop 0, then each hole) -- no Steiner points, constraint edges are never split; tris (k, 3)\n"
          "uint32 indexes verts, covers the polygon minus its holes and is CCW.\n\n"
          "Raises ValueError for fewer than 3 points, all-collinear or non-finite input, duplicate\n"
          "points, self-intersecting / touching boundaries, a hole outside the outline, or any other\n"
          "triangulation failure.");

    m.def(
        "tess_tracks",
        []() {
            nb::list out;
            for (const auto &t : adacpp::ngeom::track_infos()) {
                nb::dict d;
                d["name"] = t.name;
                d["label"] = t.label;
                d["description"] = t.description;
                d["watertight"] = t.watertight;
                d["default"] = t.is_default;
                d["neutral"] = t.neutral;
                out.append(d);
            }
            return out;
        },
        "Enumerate the tessellation tracks THIS BUILD provides: a list of dicts with name, label, "
        "description, watertight, default, neutral. `name` is the token to pass back as the "
        "`pipeline` argument of stream_step_to_glb / tessellate_stream.\n\n"
        "This is the single source of truth for the track vocabulary: callers must NOT hardcode it. "
        "The list reflects what is actually compiled in (the taxonomy kernels are absent from the "
        "wasm build), so it answers 'what can I run here?', not 'what exists in principle'.\n\n"
        "`neutral` says whether the track meshes NEUTRAL surfaces — the OCC-free path fed by the "
        "native STEP/IFC readers and the NGEOM wire. The taxonomy tracks (occ/cgal/hybrid) are not "
        "neutral: on that path they silently mesh as if no track were selected rather than "
        "erroring, so a caller offering a track choice for a neutral path must filter on this.");

    m.def(
        "ifc_taxonomy_settings",
        []() {
            nb::list out;
            for (const auto &si : adacpp::ngeom::taxonomy_settings_info()) {
                nb::dict d;
                d["name"] = si.name;
                d["type"] = si.type;
                d["default"] = si.default_value;
                out.append(d);
            }
            return out;
        },
        "Enumerate the ifcopenshell taxonomy ConversionSettings (name, type, default) so "
        "Python / the frontend can render + override them via tessellate_stream(settings=...).");

    m.def("meshopt_simplify_mesh", &meshopt_simplify_mesh_impl, "positions"_a, "indices"_a, "threshold"_a = 0.75f,
          "target_error"_a = 0.0f,
          "merge cleanup: meshopt_simplify (border-locked) toward threshold*index_count "
          "within target_error, then drop degenerate triangles + compact. positions xyz-interleaved "
          "float, indices uint32. Returns (positions, indices). target_error 0.0 = lossless "
          "coplanar-triangle collapse.");

    m.def("meshopt_encode_vertex_buffer", &meshopt_encode_vertex_buffer_impl, "data"_a, "count"_a, "stride"_a,
          "EXT_meshopt_compression: encode a vertex buffer (count vertices x stride bytes).");
    m.def("meshopt_encode_index_sequence", &meshopt_encode_index_sequence_impl, "indices"_a, "count"_a,
          "vertex_count"_a,
          "EXT_meshopt_compression: encode an index sequence (count uint32 indices; order-preserving).");
    m.def("meshopt_decode_vertex_buffer", &meshopt_decode_vertex_buffer_impl, "data"_a, "count"_a, "stride"_a,
          "Decode a meshopt vertex buffer back to count x stride raw bytes. Raises ValueError when the "
          "data does not decode or stride is not a multiple of 4 in 4..256.");
    m.def("meshopt_decode_index_sequence", &meshopt_decode_index_sequence_impl, "data"_a, "count"_a, "index_size"_a,
          "Decode a meshopt index sequence back to count indices of index_size (2/4) bytes. Raises "
          "ValueError when the data does not decode or index_size is not 2 or 4.");

    m.def("tessellate_box", &tessellate_box_impl, "dx"_a, "dy"_a, "dz"_a,
          "Convenience: build a box and tessellate it in one call.");

    m.def("bbox", &bbox_impl, "shape"_a, "optimal"_a = true,
          "Axis-aligned bounding box of a shape, returned as "
          "(xmin, ymin, zmin, xmax, ymax, zmax). optimal=True gives a tight, "
          "BSpline/B-rep-aware box (AddOptimal); optimal=False is a fast loose "
          "box (Add) for rough-extent probes that don't need per-face refinement.");

    m.def("obb", &obb_impl, "shape"_a,
          "Oriented bounding box of a shape, returned as "
          "((cx, cy, cz), (hx, hy, hz)) — world-space barycenter and OBB "
          "half-sizes.");

    m.def("from_topods_pointer", &from_topods_pointer_impl, "ptr"_a,
          "Wrap an OCCT TopoDS_Shape addressed by a raw pointer (typically "
          "produced by `int(pyocc_shape.this)`) into a ShapeHandle.");

    m.def("read_step_bytes", &read_step_bytes_impl, "data"_a,
          "Parse a STEP file from a bytes buffer into a ShapeHandle, in millimetres whatever the file's length unit.");

    m.def("read_step_shapes", &read_step_shapes_impl, "data"_a, "unit"_a = "M", "matrix"_a = nb::none(),
          "each_solid_once"_a = false,
          "Read a STEP file (bytes) via OCAF into a list of StepShapeData (shape + "
          "label name + color), converting the file's length unit to `unit` (default M). "
          "`matrix` (optional) is applied to every shape after its assembly locations, in `unit`: the "
          "top 3 rows of a 4x4 affine, 12 row-major doubles, as for `transform`; rigid or "
          "uniform-scale only (ValueError otherwise). "
          "By default a part is listed whole and then every solid, face or other sub-shape in it with a "
          "colour of its own again, so a coloured solid in a part of several is listed twice: do not sum "
          "volumes or count solids over that list. With `each_solid_once=True` every solid is there once "
          "for each use of its part: a part in which a solid has a colour of its own is listed as its "
          "solids, each with its own colour, else the part's, and its own name, else the part's; loose "
          "shells, faces and wires beside them follow as one compound with the part's name and colour. "
          "Any other part is one entry. Colours of single faces, edges and shells are left out then. "
          "With the environment variable ADACPP_STEP_SHAPES=native the shapes are made from this library's own STEP "
          "reader, which is faster and needs less memory, if it can make all of them: one part that it refuses "
          "leaves the whole file to OCCT's reader. It takes solids with faces on planes, cylinders, cones and tori "
          "between lines, circles and ellipses. `made_by` of each shape says which reader made it, 'native' or "
          "'occt', and `reason` why it wasn't the native one: the first thing in the file that it refused, with "
          "the number of the record where there is one, or that it wasn't asked for. "
          "Backs adapy's StepStore under the adacpp doc backend.");

    m.def("write_glb_bytes", &write_glb_bytes_impl, "shape"_a, "linear_deflection"_a = 0.1,
          "Tessellate a ShapeHandle and write a binary glTF (.glb) into "
          "a bytes buffer. linear_deflection<=0 falls back to 0.1. NOTE: a bare ShapeHandle "
          "carries no colour, so the GLB has NO materials — for STEP input use "
          "step_bytes_to_glb_bytes, which keeps the file's colours.");

    m.def("step_bytes_to_glb_bytes", &step_bytes_to_glb_bytes_impl, "data"_a, "linear_deflection"_a = 0.1,
          "angular_deg"_a = 20.0, "unit"_a = "M",
          "STEP (bytes) -> binary glTF (.glb) (bytes) in one pass via OCAF, keeping the file's "
          "names, assembly tree and colours (both solid-level and per-face) in the GLB's "
          "materials. This is the colour-preserving replacement for read_step_bytes + "
          "write_glb_bytes, which between them drop every colour (plain STEPControl_Reader has no "
          "XCAF layer; the writer builds a document with no ColorTool) and yield a materialless, "
          "uniformly grey model. Converts the file's length unit to `unit` (default M).");

    // --- shape-algebra verbs (mirror adapy's CadBackend) ---

    m.def(
        "fill_and_recut",
        [](const std::string &body, const std::vector<double> &region, double tol) {
            if (!region.empty() && region.size() != 6)
                throw std::invalid_argument("region has " + std::to_string(region.size()) +
                                            " values, needs 6 (or none: the whole body)");
            TopoDS_Shape s = adacpp::sweepcut::read_brep(body);
            Bnd_Box box;
            if (region.size() == 6)
                box.Update(region[0], region[1], region[2], region[3], region[4], region[5]);
            std::string note;
            TopoDS_Shape r = adacpp::sweepcut::fill_and_recut(s, region.size() == 6 ? &box : nullptr, tol, note);
            return std::make_pair(adacpp::sweepcut::write_brep(r), note);
        },
        "body"_a, "region"_a = std::vector<double>{}, "tol"_a = 0.0,
        "Fill and re-cut: the region (xmin, ymin, zmin, xmax, ymax, zmax; empty: the whole body) is "
        "filled with a fresh box and cut back to the body, giving it new topology with the same "
        "geometry. Kept only if valid, free of self-interference and volume-preserving (1e-6). "
        "Returns (BREP text, note on what was replaced or why not).");

    m.def(
        "fill_and_recut_extrude",
        [](const std::string &body, const std::vector<double> &direction, double s0, double s1, double tol) {
            if (direction.size() != 3)
                throw std::invalid_argument("direction needs 3 values");
            std::string note;
            TopoDS_Shape r = adacpp::sweepcut::fill_and_recut_extrude(
                adacpp::sweepcut::read_brep(body), gp_Dir(direction[0], direction[1], direction[2]), s0, s1, tol, note);
            return std::make_pair(adacpp::sweepcut::write_brep(r), note);
        },
        "body"_a, "direction"_a, "s0"_a, "s1"_a, "tol"_a = 0.0,
        "Fill and re-cut, extrude mode: the body rebuilt from its slab (its footprint across `direction`, "
        "extruded from s0 to s1 along it) cut back to its shape. Returns (BREP text, note).");
    m.def(
        "fill_and_recut_bodies",
        [](const std::vector<std::string> &bodies, const std::vector<double> &region, double tol) {
            if (region.size() != 6)
                throw std::invalid_argument("region needs 6 values");
            std::vector<TopoDS_Shape> in;
            for (const auto &b : bodies)
                in.push_back(adacpp::sweepcut::read_brep(b));
            Bnd_Box box;
            box.Update(region[0], region[1], region[2], region[3], region[4], region[5]);
            std::vector<std::string> notes, out;
            for (const auto &s : adacpp::sweepcut::fill_and_recut_bodies(in, box, tol, notes))
                out.push_back(adacpp::sweepcut::write_brep(s));
            return std::make_pair(out, notes);
        },
        "bodies"_a, "region"_a, "tol"_a = 0.0,
        "Fill and re-cut a group of bodies over one region from one fill box (a \"clay\" merge of the "
        "region, re-cut to each body's shape). Returns (BREP texts, notes).");
    m.def(
        "cut_cell_by_edge_extrusion",
        [](const std::string &cell, const std::vector<double> &edge, const std::vector<double> &direction,
           const std::vector<std::string> &neighbours) {
            if (direction.size() != 3)
                throw std::invalid_argument("direction needs 3 values");
            std::vector<TopoDS_Shape> nb;
            for (const auto &b : neighbours)
                nb.push_back(adacpp::sweepcut::read_brep(b));
            std::string note;
            auto res = adacpp::sweepcut::cut_by_edge_extrusion(adacpp::sweepcut::read_brep(cell), nb, edge,
                                                               gp_Vec(direction[0], direction[1], direction[2]), note);
            std::vector<std::string> out;
            for (const auto &s : res)
                out.push_back(adacpp::sweepcut::write_brep(s));
            return std::make_pair(out, note);
        },
        "cell"_a, "edge"_a, "direction"_a, "neighbours"_a = std::vector<std::string>{},
        "Cut a cell by extruding an edge (segment: 6 values, arc: 9 values a, mid, b) along `direction` "
        "across the cell to its opposite face, splitting it there; the neighbours given get the same "
        "cut so the new edges are imprinted on their shared faces. Returns (BREP texts: the cell, then "
        "the neighbours; note).");
    nb::class_<adacpp::sweepcut::PlateSplit>(m, "PlateSplit")
        .def_ro("brep", &adacpp::sweepcut::PlateSplit::brep)
        .def_ro("ok", &adacpp::sweepcut::PlateSplit::ok)
        .def_ro("cells", &adacpp::sweepcut::PlateSplit::cells)
        .def_ro("tools_failed", &adacpp::sweepcut::PlateSplit::tools_failed)
        .def_ro("seconds", &adacpp::sweepcut::PlateSplit::seconds)
        .def_ro("note", &adacpp::sweepcut::PlateSplit::note);
    m.def(
        "split_plates",
        [](const std::vector<std::string> &bodies, const std::vector<std::vector<std::array<double, 9>>> &lines,
           const std::vector<std::vector<std::array<double, 12>>> &arcs, int threads) {
            nb::gil_scoped_release release;
            return adacpp::sweepcut::split_plates(bodies, lines, arcs, threads);
        },
        "bodies"_a, "lines"_a, "arcs"_a, "threads"_a = 0,
        "Split each body (BREP text) on its own by its own cut tools (segments [a, b, v] and arcs "
        "[a, mid, b, v]; one list of each per body), bodies in parallel (threads 0: all cores; serial "
        "under wasm). Each split is sweep_cut's per-cell path: exact, fuzzy, fill-and-re-cut, then the "
        "tools in halves. A result whose volume changes is rejected and the body returned unsplit.");
    {
        namespace pc = adacpp::platecore;
        using PS = pc::PlateState;
        nb::class_<pc::SplitOut>(m, "PlateSplitOut")
            .def_ro("status", &pc::SplitOut::status)
            .def_ro("pieces", &pc::SplitOut::pieces)
            .def_ro("why", &pc::SplitOut::why)
            .def_ro("sections", &pc::SplitOut::sections)
            .def_ro("lost", &pc::SplitOut::lost)
            .def_ro("volume_lost", &pc::SplitOut::volume_lost)
            .def_ro("section_point", &pc::SplitOut::section_point)
            .def_ro("touched", &pc::SplitOut::touched);
        nb::class_<PS>(m, "PlateState",
                       "One plate's cells as solids under stable ids, with a face -> cells table. Operations "
                       "touch a cell and its face neighbours only (no global model).")
            .def(nb::init<>())
            .def_static("from_brep", &PS::from_brep, "text"_a, "Cells = the solids of the BREP, ids 1.. in order.")
            .def(
                "to_brep",
                [](const PS &s, const std::vector<int> &order) {
                    for (int id : order.empty() ? s.ids() : order)
                        require_shape(s.get(id), "PlateState.to_brep");
                    return s.to_brep(order);
                },
                "order"_a = std::vector<int>{}, "BREP text of the cells in `order` (all, in id order, when empty).")
            .def_rw("closed_check", &PS::closed_check, "Split trials also refuse pieces with an open shell.")
            .def_rw(
                "exact_trial", &PS::exact_trial,
                "Split trials run non-destructively and the adopted fuse again in place (the results of a kernel that "
                "tries on copies); False: one fuse in place.")
            .def("ids", &PS::ids)
            .def("__len__", &PS::size)
            .def("has", &PS::has, "id"_a)
            .def("volume", &PS::volume, "id"_a)
            .def(
                "centroid",
                [](const PS &s, int id) { return pc::centroid_of(require_shape(s.get(id), "PlateState.centroid")); },
                "id"_a)
            .def(
                "bbox", [](const PS &s, int id) { return pc::bbox_of(s.get(id)); }, "id"_a)
            .def("face_neighbours", &PS::face_neighbours, "id"_a)
            .def("face_count", &PS::face_count, "which"_a = std::vector<int>{})
            .def("face_area", &PS::face_area, "which"_a = std::vector<int>{},
                 "Area of the distinct faces of the cells (a shared face counts once).")
            .def("shared_face_area", &PS::shared_face_area, "id"_a,
                 "{neighbour id: area of the faces the cell shares with it}.")
            .def(
                "shape", [](const PS &s, int id) { return ShapeHandle(s.get(id)); }, "id"_a)
            .def(
                "pointer", [](const PS &s, int id) { return reinterpret_cast<uintptr_t>(&s.get(id)); }, "id"_a,
                "Address of the cell's TopoDS_Shape (gmsh importShapesNativePointer); valid while the cell lives.")
            .def(
                "add", [](PS &s, const ShapeHandle &h) { return s.add(h.topods()); }, "shape"_a)
            .def("remove", &PS::remove, "id"_a)
            .def(
                "replace",
                [](PS &s, const std::vector<int> &olds, const std::vector<std::vector<ShapeHandle>> &ims) {
                    std::vector<std::vector<TopoDS_Shape>> v(ims.size());
                    for (size_t i = 0; i < ims.size(); ++i)
                        for (const auto &h : ims[i])
                            v[i].push_back(h.topods());
                    return s.replace(olds, v);
                },
                "olds"_a, "images"_a,
                "Adopt general-fuse images: a cell with one unshared image keeps its id, other images get new "
                "ids in order. Returns the ids per old cell.")
            .def(
                "split_plane",
                [](PS &s, int id, std::array<double, 3> p0, std::array<double, 3> n, double min_rel, double fuzzy,
                   int safe, double rtol) {
                    nb::gil_scoped_release release;
                    return s.split_plane(id, p0, n, min_rel, fuzzy, safe, rtol);
                },
                "id"_a, "point"_a, "normal"_a, "min_rel"_a = 0.0, "fuzzy"_a = 0.0, "safe"_a = 1, "rtol"_a = 5e-5,
                "Split a cell (with its face neighbours, which take the imprint) by the plane clipped to it. "
                "safe 1: checked on the cell and its neighbours; 2: trial on the cell alone; 0: none.")
            .def(
                "split_faces",
                [](PS &s, int id, const std::vector<ShapeHandle> &faces, double min_rel, double fuzzy, int safe,
                   double rtol) {
                    std::vector<TopoDS_Shape> f;
                    for (const auto &h : faces)
                        for (TopExp_Explorer x(h.topods(), TopAbs_FACE); x.More(); x.Next())
                            f.push_back(x.Current());
                    nb::gil_scoped_release release;
                    return s.split_cell(id, f, min_rel, fuzzy, safe, rtol);
                },
                "id"_a, "faces"_a, "min_rel"_a = 0.0, "fuzzy"_a = 0.0, "safe"_a = 1, "rtol"_a = 5e-5,
                "As split_plane, with the section faces given (e.g. computed elsewhere).")
            .def(
                "split_rect",
                [](PS &s, int id, std::array<double, 3> a, std::array<double, 3> b, std::array<double, 3> v,
                   double min_rel, double fuzzy, int safe, double rtol) {
                    nb::gil_scoped_release release;
                    return s.split_rect(id, a, b, v, min_rel, fuzzy, safe, rtol);
                },
                "id"_a, "a"_a, "b"_a, "v"_a, "min_rel"_a = 0.0, "fuzzy"_a = 0.0, "safe"_a = 1, "rtol"_a = 5e-5,
                "As split_plane, the section being the rectangle swept by segment [a, b] along v.");
        m.def(
            "general_fuse",
            [](const std::vector<ShapeHandle> &args, double fuzzy, bool simplify) {
                std::vector<TopoDS_Shape> a;
                for (const auto &h : args)
                    a.push_back(h.topods());
                pc::GFResult g;
                {
                    nb::gil_scoped_release release;
                    g = pc::general_fuse(a, fuzzy, false, simplify);
                }
                if (!g.ok)
                    throw std::runtime_error(g.error);
                // the distinct image solids, and per argument the indices of its images among them (a piece
                // two arguments share - an overlap - has one index)
                TopTools_IndexedMapOfShape um;
                std::vector<std::vector<int>> idx(g.images.size());
                for (size_t i = 0; i < g.images.size(); ++i)
                    for (const auto &x : g.images[i])
                        idx[i].push_back(um.Add(x) - 1);
                std::vector<ShapeHandle> shapes;
                for (int k = 1; k <= um.Extent(); ++k)
                    shapes.emplace_back(um(k));
                return std::make_pair(shapes, idx);
            },
            "args"_a, "fuzzy"_a = 0.0, "simplify"_a = false,
            "General fuse of shapes (non-destructive). Returns (the distinct image solids, per argument the "
            "indices of the solids it became - itself when unchanged). Raises when the builder fails.");
        nb::class_<pc::ToleranceSnapshot>(m, "ToleranceSnapshot",
                                          "The tolerances of the vertices, edges and faces of some shapes, to put "
                                          "back after a general fuse whose result is dropped.")
            .def("__init__",
                 [](pc::ToleranceSnapshot *t, const std::vector<ShapeHandle> &shapes) {
                     std::vector<TopoDS_Shape> v;
                     for (const auto &h : shapes)
                         v.push_back(h.topods());
                     new (t) pc::ToleranceSnapshot(v);
                 })
            .def("restore", &pc::ToleranceSnapshot::restore);
        nb::class_<pc::SolidClassifier>(m, "SolidClassifier",
                                        "Point classification against one solid, set up once and asked many times.")
            .def(
                "__init__",
                [](pc::SolidClassifier *t, const ShapeHandle &h) { new (t) pc::SolidClassifier(h.topods()); },
                "solid"_a)
            .def("states", &pc::SolidClassifier::states, "points"_a, "tol"_a = 1e-7,
                 "TopAbs_State per point: 0 IN, 1 OUT, 2 ON, 3 UNKNOWN.");
        m.def(
            "fuse_unify",
            [](const ShapeHandle &a, const ShapeHandle &b) -> std::optional<ShapeHandle> {
                TopoDS_Shape s = pc::fuse_unify(a.topods(), b.topods());
                if (s.IsNull())
                    return std::nullopt;
                return ShapeHandle(s);
            },
            "a"_a, "b"_a, "Copies of a and b fused into one solid (same domains unified), or None.");
        m.def(
            "clip_face",
            [](const ShapeHandle &face, const ShapeHandle &solid) {
                std::vector<ShapeHandle> o;
                for (TopExp_Explorer x(face.topods(), TopAbs_FACE); x.More(); x.Next())
                    for (const auto &y : pc::clip_face(x.Current(), solid.topods()))
                        o.emplace_back(y);
                return o;
            },
            "face"_a, "solid"_a, "The faces of `face` clipped to the solid (their parts inside it).");
        m.def(
            "shares_face",
            [](const std::vector<ShapeHandle> &a, const std::vector<ShapeHandle> &b) {
                TopTools_IndexedMapOfShape fa;
                for (const auto &h : a)
                    TopExp::MapShapes(h.topods(), TopAbs_FACE, fa);
                for (const auto &h : b)
                    for (TopExp_Explorer x(h.topods(), TopAbs_FACE); x.More(); x.Next())
                        if (fa.Contains(x.Current()))
                            return true;
                return false;
            },
            "a"_a, "b"_a, "Whether a shape of `a` and a shape of `b` share a face (the same face, not a copy).");
        m.def(
            "copy_shapes",
            [](const std::vector<ShapeHandle> &shapes) {
                std::vector<ShapeHandle> o;
                for (const auto &h : shapes)
                    o.emplace_back(BRepBuilderAPI_Copy(h.topods()).Shape());
                return o;
            },
            "shapes"_a,
            "Deep copies (BRepBuilderAPI_Copy), one per shape: a general fuse on them leaves the originals as they "
            "were.");
        m.def(
            "shape_from_brep", [](const std::string &text) { return ShapeHandle(pc::read_brep(text)); }, "text"_a,
            "The shape of a BREP text.");
        m.def(
            "plane_section",
            [](const ShapeHandle &solid, std::array<double, 3> p0, std::array<double, 3> n, bool copy_solid) {
                const TopoDS_Shape &s = solid.topods();
                TopoDS_Shape f = pc::plane_cover(pc::bbox_of(s), gp_Pnt(p0[0], p0[1], p0[2]), gp_Dir(n[0], n[1], n[2]));
                std::vector<ShapeHandle> o;
                for (const auto &x : pc::clip_face(f, s, copy_solid))
                    o.emplace_back(x);
                return o;
            },
            "solid"_a, "point"_a, "normal"_a, "copy_solid"_a = true,
            "The plane through point with normal, clipped to the solid: its section faces (empty when it misses).");
        m.def(
            "shape_bbox", [](const ShapeHandle &h) { return pc::bbox_of(h.topods()); }, "shape"_a,
            "Bounding box (xmin, ymin, zmin, xmax, ymax, zmax), tolerances included.");
        m.def(
            "shell_closed", [](const ShapeHandle &h) { return pc::shell_closed(h.topods()); }, "shape"_a,
            "Every edge used an even number of times by the boundary faces (a seam twice): no free edge.");
        m.def(
            "max_tolerance", [](const ShapeHandle &h) { return pc::max_tolerance(h.topods()); }, "shape"_a,
            "The largest tolerance of a vertex, edge or face of the shape.");
        m.def(
            "tighten_tolerance",
            [](const ShapeHandle &h, double tmin) {
                bool valid = false;
                TopoDS_Shape r = pc::tighten_tolerance(h.topods(), tmin, valid);
                return std::make_pair(ShapeHandle(r), valid);
            },
            "shape"_a, "tmin"_a = 1e-7,
            "(a copy with the tolerances recomputed from the geometry, whether that copy is valid): every tolerance "
            "is set to `tmin`, then the edges, vertices and faces get what they need. Left-over tolerances of fuzzy "
            "booleans make later booleans lose pieces silently.");
        m.def(
            "shape_centroid",
            [](const ShapeHandle &h) { return pc::centroid_of(require_shape(h.topods(), "shape_centroid")); },
            "shape"_a);
        m.def(
            "shapes_from_brep",
            [](const std::string &text) {
                std::vector<ShapeHandle> o;
                TopoDS_Shape s = pc::read_brep(text);
                for (TopExp_Explorer x(s, TopAbs_SOLID); x.More(); x.Next())
                    o.emplace_back(x.Current());
                return o;
            },
            "text"_a, "The solids of a BREP text, in order.");
    }
    doubtful_result_warning = PyErr_NewExceptionWithDoc(
        "adacpp.cad.DoubtfulResultWarning",
        "A check refused the result of an operation. The result is returned all the same, and may be wrong.",
        PyExc_RuntimeWarning, nullptr);
    if (!doubtful_result_warning)
        throw nb::python_error();
    m.attr("DoubtfulResultWarning") = nb::borrow(doubtful_result_warning);

    m.def(
        "boolean", &boolean_impl, "op"_a, "a"_a, "b"_a, "compare_volumes"_a = false, "report"_a = nb::none(),
        "CSG of two shapes. op is one of 'UNION', 'INTERSECTION', "
        "'DIFFERENCE' (a - b).\n\n"
        "The kernel can give a wrong result without an error. So the result of closed solids is checked, and one that "
        "is refused is returned with a DoubtfulResultWarning that says what was found. A difference is asked for the "
        "faces that b has to leave in it, and for a volume that a and b allow. A union or an intersection is asked "
        "for its volume only: a union has no less than the larger solid and no more than both, an intersection no "
        "more than the smaller one. That finds less than half of the wrong unions and intersections. "
        "compare_volumes=True finds more, for any op: the volumes of the result and of the opposite operation have "
        "to add up. It takes that operation too, and so about twice the time.\n\n"
        "report: a list to which a dict is appended: 'checked' is 'usual' (a difference), 'bounds' (a union or an "
        "intersection), 'full' (with compare_volumes) or 'none'; 'unchecked' says why it is less than was asked for; "
        "'doubt' is what the warning says, or empty. Nothing is checked, and no warning given, when a or b is "
        "anything but closed solids turned the right way: a face, a shell, a half space.\n\n"
        "The tolerances of a and b may grow where they meet.");

    m.def("transform", &transform_impl, "shape"_a, "matrix"_a, "copy"_a = true,
          "Apply a 4x4 affine transform (top 3 rows, 12 row-major doubles) to "
          "a shape. copy mirrors BRepBuilderAPI_Transform's copy flag. Rigid or uniform-scale "
          "only: a stretch or shear raises ValueError instead of being silently made uniform.");

    m.def("distance", &distance_impl, "a"_a, "b"_a, "Minimal distance between two shapes.");

    m.def("serialize", &serialize_impl, "shape"_a, "Serialize a shape to a BREP string (triangulation cleaned first).");

    m.def("is_valid", &is_valid_impl, "shape"_a, "Topological + geometric validity (BRepCheck_Analyzer).");

    m.def("area", &area_impl, "shape"_a, "Total surface area (GProp).");
    m.def("shape_type", &shape_type_impl, "shape"_a,
          "Topological kind: solid/shell/face/wire/edge/vertex/compound/compsolid.");
    m.def("face_surface_type", &face_surface_type_impl, "shape"_a,
          "Geometric surface kind of a face: plane/cylinder/cone/sphere/torus/bspline/...");
    m.def("is_planar_face", &is_planar_face_impl, "shape"_a, "tol"_a = 1e-6,
          "Whether a face's surface is geometrically planar (GeomLib_IsPlanarSurface probe): "
          "flat B-spline loft panels return True, genuinely-ruled corner panels return False.");

    m.def("volume", &volume_impl, "shape"_a, "Solid volume (BRepGProp::VolumeProperties).");

    m.def("faces", &faces_impl, "shape"_a, "List of face sub-shapes as ShapeHandles.");

    m.def("solids", &solids_impl, "shape"_a, "List of solid sub-shapes as ShapeHandles.");

    m.def("edges", &edges_impl, "shape"_a,
          "List of unique edge sub-shapes as ShapeHandles, in first-encounter "
          "order. An edge incident to several faces is reported once; an edge "
          "instanced at several placements stays distinct.");

    m.def("to_topods_pointer", &to_topods_pointer_impl, "shape"_a,
          "Address of the wrapped OCCT TopoDS_Shape (for ABI-compatible OCCT "
          "consumers like gmsh; mirrors pythonocc's int(shape.this)). Valid "
          "only while the ShapeHandle is alive.");

    m.def("vertex_points", &vertex_points_impl, "shape"_a, "List of unique vertex coordinates as (x, y, z) tuples.");

    m.def("edge_parameter_range", &edge_parameter_range_impl, "edge"_a,
          "(first, last) parameter of the edge's 3D curve (BRepAdaptor_Curve). `edge` is an edge or a "
          "shape holding exactly one. A degenerated edge gives (0, 0).");

    m.def("edge_values", &edge_values_impl, "edge"_a, "params"_a,
          "Exact points (x, y, z) on the edge's 3D curve at the given curve parameters "
          "(BRepAdaptor_Curve::Value, Location applied; any curve type). `edge` is an edge or a shape "
          "holding exactly one. A degenerated edge evaluates to its vertex.");

    m.def("edge_samples", &edge_samples_impl, "shape"_a, "n"_a = 5,
          "Per edge of `shape` (the `edges` order), n exact points at equal parameter steps from the "
          "first to the last curve parameter (both included; n == 1 gives the first). Works for every "
          "curve type (line, circle, ellipse, B-spline, ...).");

    m.def("face_plane", &face_plane_impl, "face"_a,
          "Planar face's (origin, normal) as ((x,y,z),(x,y,z)), or None if "
          "the face is not planar.");

    // --- placement-aware primitive builders (ada.geom.solids parity) ---

    m.def("build_box", &build_box_impl, "location"_a, "axis"_a, "ref_dir"_a, "dx"_a, "dy"_a, "dz"_a,
          "Box with a corner at `location`, edges along the Axis2Placement3D "
          "frame (axis=Z, ref_dir=X).");

    m.def("build_cylinder", &build_cylinder_impl, "location"_a, "axis"_a, "radius"_a, "height"_a,
          "Cylinder with base centre at `location`, along `axis`.");

    m.def("build_sphere", &build_sphere_impl, "center"_a, "radius"_a, "Sphere centred at `center`.");

    m.def("make_wire", &make_wire_impl, "points"_a,
          "Polyline wire through a list of 3D points (consecutive straight "
          "edges).");

    m.def("build_cone", &build_cone_impl, "location"_a, "axis"_a, "bottom_radius"_a, "height"_a,
          "Right circular cone (apex radius 0) with base at `location`.");
    m.def("build_torus", &build_torus_impl, "location"_a, "axis"_a, "major_radius"_a, "minor_radius"_a,
          "Full torus about `axis`, of `major_radius` and `minor_radius`.");

    m.def("build_extruded_area_solid", &build_extruded_area_solid_impl, "outer"_a, "inners"_a, "location"_a, "axis"_a,
          "ref_dir"_a, "depth"_a, "is_area"_a = true,
          "Extruded area solid (beams/plates/pipe-shells): an outer profile "
          "curve + inner void curves (each a list of edge records: "
          "line=[0,p1,p2], arc=[1,start,mid,end], circle=[2,centre,axis,r]), "
          "prism-extruded by `depth` and placed at the Axis2Placement3D frame. "
          "is_area=False sweeps the outer wire alone (open lateral surface).");

    m.def("build_extruded_area_solid_tapered", &build_extruded_area_solid_tapered_impl, "outer_start"_a, "outer_end"_a,
          "location"_a, "axis"_a, "ref_dir"_a, "depth"_a, "extruded_dir"_a = std::array<double, 3>{0.0, 0.0, 1.0},
          "Tapered extruded area solid (tapered beams): loft (ThruSections) between "
          "the start outer profile and the end outer profile, the latter displaced "
          "`depth` along `extruded_dir`, then placed at the Axis2Placement3D frame. "
          "`extruded_dir` defaults to +Z, which is the right frustum; any other "
          "direction gives an oblique one. Edge records as in "
          "build_extruded_area_solid; only the outer wires are lofted.");

    m.def("loft_profiles", &loft_profiles_impl, "profiles"_a, "ruled"_a = true, "solid"_a = true,
          "Loft a ruled (or smooth) solid/shell through >=2 closed polygon "
          "section profiles (each a list of 3D points) via ThruSections.");

    m.def("section_with_plane", &section_with_plane_impl, "shape"_a, "origin"_a, "normal"_a, "size"_a = 1000.0,
          "Boolean-intersect `shape` with a finite (2*size square) planar face "
          "at (origin, normal); returns the cross-section.");

    m.def("write_step", &write_step_impl, "shapes"_a, "names"_a, "colors"_a, "filename"_a, "unit"_a = "m",
          "schema"_a = "AP214",
          "Write shapes (with per-shape name + RGB color) to a STEP file with "
          "OCAF names/colors via adacpp's bundled OCCT (no pythonocc needed).");

    m.def("write_step_solids", &write_step_solids_impl, "shapes"_a, "names"_a, "filename"_a, "unit"_a = "m",
          "colors"_a = nb::none(), "file_name"_a = "", "description"_a = "", "author"_a = "", "organization"_a = "",
          "assembly_name"_a = nb::none(), "schema"_a = "AP214",
          "Write each shape (in metres) as its own named STEP product, with no assembly root unless "
          "`assembly_name` is given. `unit` ('m' or 'mm') is the length unit the file declares; 'mm' "
          "scales the geometry by 1000 so the numbers match it. `colors` is None or one RGB (0..1) per "
          "shape. `file_name` (default: the file's name) and `description` fill FILE_NAME and "
          "FILE_DESCRIPTION; `author` and `organization` go into FILE_NAME too. `schema` is AP214, "
          "AP203 or AP242. Read back with read_step_shapes (shape + product name).");

    m.def("analyze_edge_validity", &analyze_edge_validity_impl, "shape"_a, "n_shortest"_a = 5, "short_factor"_a = 10.0,
          "width_factor"_a = 10.0, "samples"_a = 23,
          "Per-edge geometric validity of each solid of `shape` (each shell when it has no solids, else "
          "the whole shape), as a list of plain dicts. Per body: `edges` (per edge: length, tolerance, "
          "max_deviation = max 3D-curve-to-pcurve distance over its faces, as ShapeAnalysis_Edge measures "
          "it, n_faces, n_uses, midpoint), `deviation_over_tolerance`, `shortest_edges` (the n_shortest "
          "shortest), `short_edges` (length < short_factor * tolerance), `duplicate_edges` (two "
          "single-use edges along the same curve between the same points), `backtracking_loops` "
          "(consecutive wire edges that run back along each other), `zero_width_faces` (2*area/perimeter "
          "<= width_factor * face tolerance) and `min_face_width`, `odd_edges` / `closed` (an edge used "
          "an odd number of times leaves the shell open), and `valid` + `check_status` (BRepCheck status "
          "name -> count). Edge and face indices are 0-based in TopExp::MapShapes order of the body.");

    m.def("serialize_brep", &serialize_brep_impl, "shape"_a,
          "Serialize a shape to OCCT BRepTools_ShapeSet text (FormatNb 2) — the "
          "BREP string ifcopenshell.geom.serialise consumes for the IFC tessellation "
          "fallback (replaces pythonocc-only ifcopenshell.geom.occ_utils).");

    m.def("build_revolved_area_solid", &build_revolved_area_solid_impl, "outer"_a, "inners"_a, "location"_a, "axis"_a,
          "ref_dir"_a, "axis_location"_a, "axis_direction"_a, "angle_deg"_a, "is_area"_a = true,
          "Revolved area solid (pipe-shell elbows): build the profile (same "
          "edge-record encoding as build_extruded_area_solid), place it at the "
          "Axis2Placement3D frame, then revolve around the world axis "
          "(axis_location, axis_direction) by angle_deg degrees. is_area=False "
          "revolves the outer wire alone.");

    m.def("build_fixed_reference_swept_area_solid", &build_fixed_reference_swept_area_solid_impl, "directrix"_a,
          "profile_outer"_a, "location"_a,
          "Fixed-reference swept area solid (PrimSweep / pipe bends): sweep the "
          "profile outer wire along the directrix spine (both in the same "
          "edge-record encoding as build_extruded_area_solid) with "
          "MakePipeShell + round-corner transitions, make a solid, and "
          "translate to `location`.");

    m.def("build_swept_disk_solid", &build_swept_disk_solid_impl, "directrix"_a, "radius"_a, "inner_radius"_a = 0.0,
          "Swept-disk solid (IfcSweptDiskSolid — pipes/rods): sweep a circular "
          "(annular when inner_radius>0) disk along the directrix spine (edge "
          "records). The disk is placed at the spine start normal to its tangent "
          "and kept perpendicular by MakePipeShell.");

    m.def("make_halfspace", &make_halfspace_impl, "origin"_a, "normal"_a, "flip"_a,
          "Infinite half-space solid bounded by the plane (origin, normal); "
          "`flip` selects which side is solid. Used as a CSG cutter.");

    m.def("cut_surfaces", &cut_surfaces_impl, "solid"_a, "cutters"_a, "deflection"_a, "tol"_a, "report"_a = nb::none(),
          "Cut `solid` by each cutter in turn and return, for every result face originating from a "
          "cutter, plain data: (surface_type, (nx,ny,nz), outer_edges, "
          "outer_polyline, inner_polylines). Curved edges are discretized to "
          "`deflection`; points within `tol` are de-duplicated. Each cut is "
          "checked as `boolean` checks a difference, with the same warning; "
          "`report` gets one dict for each cutter.");

    m.def("build_bspline_surface_face", &build_bspline_surface_face_impl, "u_degree"_a, "v_degree"_a,
          "control_points"_a, "u_knots"_a, "v_knots"_a, "u_mults"_a, "v_mults"_a, "weights"_a, "tol"_a = 1e-6,
          "Trimmed face over a B-spline surface (knots; rational if weights given). "
          "control_points row-major [num_u][num_v]; weights empty => non-rational. "
          "Natural-UV MakeFace (PlateCurved / loft-derived surfaces).");

    m.def("build_advanced_face_bspline", &build_advanced_face_bspline_impl, "u_degree"_a, "v_degree"_a,
          "control_points"_a, "u_knots"_a, "v_knots"_a, "u_mults"_a, "v_mults"_a, "weights"_a, "bounds"_a,
          "Bounds-trimmed AdvancedFace over a B-spline surface. bounds[0] is the outer "
          "boundary, the rest are holes; each edge is a 3D edge record or a kind-6 2D "
          "pcurve record laid on the surface. Ports make_face_from_geom (SAT-pcurve path).");

    m.def("build_advanced_face_planar", &build_advanced_face_planar_impl, "loc"_a, "axis"_a, "ref_dir"_a, "bounds"_a,
          "Bounds-trimmed AdvancedFace over a Plane inferred from the (planar) boundary wire "
          "(MakeFace OnlyPlane). bounds[0] outer, rest holes; 3D edge records. loc/axis/ref_dir "
          "are accepted for parity but unused. Ports make_closed_shell_from_geom's planar path.");

    m.def("build_advanced_face_cylindrical", &build_advanced_face_cylindrical_impl, "loc"_a, "axis"_a, "ref_dir"_a,
          "radius"_a, "bounds"_a,
          "Bounds-trimmed AdvancedFace over a Geom_CylindricalSurface. loc is the cylinder "
          "axis base, axis its direction, ref_dir the U reference, radius its radius. bounds[0] "
          "outer, rest holes; 3D edge records (LINE/CIRCLE). Ports make_closed_shell_from_geom's "
          "AdvancedFace(CylindricalSurface) path for tube/pipe walls.");

    m.def("build_advanced_face_conical", &build_advanced_face_conical_impl, "loc"_a, "axis"_a, "ref_dir"_a, "radius"_a,
          "semi_angle"_a, "bounds"_a,
          "Bounds-trimmed AdvancedFace over a Geom_ConicalSurface (radius at the axis base, "
          "semi_angle the half-angle). bounds[0] outer, rest holes; 3D edge records.");

    m.def("build_advanced_face_toroidal", &build_advanced_face_toroidal_impl, "loc"_a, "axis"_a, "ref_dir"_a,
          "major_radius"_a, "minor_radius"_a, "bounds"_a,
          "Bounds-trimmed AdvancedFace over a Geom_ToroidalSurface (pipe elbows). "
          "bounds[0] outer, rest holes; 3D edge records.");

    m.def("build_advanced_face_surface_of_revolution", &build_advanced_face_surface_of_revolution_impl, "axis_loc"_a,
          "axis_dir"_a, "generatrix"_a, "bounds"_a,
          "Bounds-trimmed AdvancedFace over a Geom_SurfaceOfRevolution: revolve the generatrix "
          "curve record (B-spline/line/circle) about (axis_loc, axis_dir). bounds[0] outer, rest holes.");

    m.def("build_advanced_face_surface_of_linear_extrusion", &build_advanced_face_surface_of_linear_extrusion_impl,
          "direction"_a, "swept"_a, "bounds"_a,
          "Bounds-trimmed AdvancedFace over a Geom_SurfaceOfLinearExtrusion: extrude the swept "
          "curve record along direction. bounds[0] outer, rest holes; 3D edge records.");

    m.def("face_to_advanced_face", &face_to_advanced_face_impl, "face"_a,
          "Decompose a B-spline face into AdvancedFaceData (surface poles/knots + per-wire "
          "ordered edge pcurves). Reverse of build_advanced_face_bspline; ports "
          "occ_face_to_ada_face so the SAT/STEP face round-trip runs on adacpp.");

    m.def(
        "decompose_face", [](const ShapeHandle &sh) { return adacpp::face_decompose::decompose_face(sh.topods()); },
        "face"_a,
        "Decompose any face (plane, cylinder, cone, sphere, torus, B-spline; other surfaces as a "
        "converted B-spline) into DecomposedFace: the surface with its data, and each wire (outer "
        "first) in traversal order, each edge with its 3D curve (line / circle / ellipse / bspline), "
        "t_start/t_end on that curve in traversal order (t_start > t_end for an edge run against its "
        "curve), and its pcurve with the pcurve's sense relative to the 3D curve. Raises ValueError "
        "when the shape holds no face.");

    m.def("extrude_face_along_normal", &extrude_face_along_normal_impl, "face"_a, "thickness"_a,
          "Prism-extrude a face by `thickness` along its surface normal (PlateCurved "
          "thickness). Returns the bare face on thickness 0 / undefined normal / failure.");

    m.def("build_wire", &build_wire_impl, "edges"_a,
          "Build a wire from edge records (line/arc/circle/ellipse/bspline, full or "
          "parametrically trimmed). See edge_from_record for the record layout.");

    m.def("build_filled_face", &build_filled_face_impl, "edges"_a,
          "Wire-filled face (WireFilledFace): interpolate a smooth surface through "
          ">=3 boundary edges via BRepOffsetAPI_MakeFilling.");

    m.def("build_planar_face", &build_planar_face_impl, "outer"_a, "inners"_a, "location"_a, "axis"_a, "ref_dir"_a,
          "Curve-bounded planar face (shell representation): outer profile face "
          "minus inner void faces, placed at the Axis2Placement3D frame. Same "
          "edge-record encoding as build_extruded_area_solid.");

    m.def("build_face_based_surface_model", &build_face_based_surface_model_impl, "polygons"_a,
          "Fuse a list of polygon faces (each a closed loop of 3D points) into "
          "one shell.");

    // --- topology-kernel ops ---
    m.def("make_volumes_from_faces", &make_volumes_from_faces_impl, "faces"_a, "tolerance"_a = 1e-6,
          "Partition space into solids from a face soup (BOPAlgo_MakerVolume). "
          "Interior faces come out shared between the two cells they separate.");

    // Faceted B-rep -> solid in one call per solid, or many in parallel (faceted_solid.h). The
    // inputs are converted while the GIL is held; the kernel work runs without it.
    namespace fs = adacpp::faceted;
    auto batch_result = [](const std::vector<TopoDS_Shape> &shapes, const std::vector<std::string> &errors) {
        std::vector<std::optional<ShapeHandle>> out_shapes;
        std::vector<std::optional<std::string>> out_errors;
        out_shapes.reserve(shapes.size());
        out_errors.reserve(shapes.size());
        for (size_t i = 0; i < shapes.size(); ++i) {
            if (errors[i].empty()) {
                out_shapes.emplace_back(ShapeHandle(shapes[i]));
                out_errors.emplace_back(std::nullopt);
            } else {
                out_shapes.emplace_back(std::nullopt);
                out_errors.emplace_back(errors[i]);
            }
        }
        return std::make_pair(std::move(out_shapes), std::move(out_errors));
    };

    m.def(
        "solid_from_polygons",
        [](const fs::Polygons &polygons, double tolerance) {
            TopoDS_Shape shape;
            {
                nb::gil_scoped_release release;
                shape = fs::solid_from_polygons(polygons, tolerance).shape;
            }
            return ShapeHandle(shape);
        },
        "polygons"_a, "tolerance"_a = 1e-6,
        "The solid a closed set of planar polygons bounds (each polygon a loop of >=3 [x, y, z] "
        "points, or an (n, 3) array; either winding). The corners are welded within `tolerance`, each "
        "edge is made once and shared by its two faces, and the shell is wound consistently and turned "
        "outward -- linear in the number of faces, no sewing and no boolean. Polygons that are not one "
        "closed 2-manifold shell of simple planar faces that way go to BOPAlgo_MakerVolume instead. "
        "Raises ValueError when the polygons bound no volume.");

    m.def(
        "solid_from_mesh",
        [](const std::vector<fs::Point> &vertices, const std::vector<std::vector<int>> &faces, double tolerance) {
            TopoDS_Shape shape;
            {
                nb::gil_scoped_release release;
                shape = fs::solid_from_mesh(vertices, faces, tolerance).shape;
            }
            return ShapeHandle(shape);
        },
        "vertices"_a, "faces"_a, "tolerance"_a = 1e-6,
        "solid_from_polygons for an indexed mesh: `vertices` as [x, y, z] rows (or an (n, 3) array) "
        "and `faces` as loops of 0-based indices into them (triangles or polygons). Vertices that "
        "coincide within `tolerance` are welded too.");

    m.def(
        "solid_from_polygons_route",
        [](const fs::Polygons &polygons, double tolerance) {
            nb::gil_scoped_release release;
            return std::string(fs::method_name(fs::solid_from_polygons(polygons, tolerance).method));
        },
        "polygons"_a, "tolerance"_a = 1e-6,
        "Which step solid_from_polygons builds these polygons with: 'direct' (welded shared-edge "
        "shell) or 'maker_volume'. A diagnostic: builds the solid and discards it.");

    m.def(
        "solids_from_polygons_batch",
        [batch_result](const std::vector<fs::Polygons> &items, double tolerance, int threads) {
            std::vector<TopoDS_Shape> shapes;
            std::vector<std::string> errors;
            std::vector<fs::Method> methods;
            {
                nb::gil_scoped_release release;
                fs::solids_from_polygons_batch(items, tolerance, threads, adacpp::effective_concurrency(), shapes,
                                               errors, methods);
            }
            return batch_result(shapes, errors);
        },
        "items"_a, "tolerance"_a = 1e-6, "threads"_a = 0,
        "solid_from_polygons for many solids at once, in parallel with the GIL released. `items` is "
        "a list of polygon lists; `threads` 0 uses every core (the cgroup quota where there is one). "
        "Returns (shapes, errors), both as long as `items`: shapes[i] is the solid and errors[i] "
        "None, or shapes[i] None and errors[i] why it failed. One failure does not stop the rest.");

    m.def(
        "solids_from_meshes_batch",
        [batch_result](const std::vector<fs::Mesh> &items, double tolerance, int threads) {
            std::vector<TopoDS_Shape> shapes;
            std::vector<std::string> errors;
            std::vector<fs::Method> methods;
            {
                nb::gil_scoped_release release;
                fs::solids_from_meshes_batch(items, tolerance, threads, adacpp::effective_concurrency(), shapes, errors,
                                             methods);
            }
            return batch_result(shapes, errors);
        },
        "items"_a, "tolerance"_a = 1e-6, "threads"_a = 0,
        "solid_from_mesh for many solids at once, like solids_from_polygons_batch: `items` is a list "
        "of (vertices, faces) pairs. Returns (shapes, errors).");

    m.def("sew_faces", &sew_faces_impl, "faces"_a, "tolerance"_a = 1e-6,
          "Sew faces into one connected shell (BRepBuilderAPI_Sewing). For OPEN "
          "surface models (IfcShellBasedSurfaceModel / open shell) that don't "
          "bound a volume, where make_volumes_from_faces would yield nothing. More "
          "than 1000 faces are NOT sewn: they come back unconnected, as a compound. "
          "The environment variable ADACPP_SEW_MAX_FACES sets another limit.");

    m.def("replace_face_plane", &replace_face_plane_impl, "shape"_a, "faces"_a, "plane_origin"_a, "plane_normal"_a,
          "tol"_a = 1e-6, "max_tol"_a = 0.0,
          "Move the planar faces `faces` (indices in the `faces(shape)` order) of the one solid in `shape` onto "
          "the plane (plane_origin, plane_normal; either normal sense) and re-intersect their neighbours: "
          "the other faces keep their surfaces (planar or curved), the edges and vertices of the moved faces "
          "are recomputed as surface/surface and curve/surface intersections (a circle on a tilted face "
          "becomes an ellipse). The face count and order are kept. The result is checked (BRepCheck valid, one "
          "solid with one closed shell, same face count, positive volume, moved vertices on the plane, "
          "tolerances <= max_tol, default 1000*tol). Returns (solid, report) with report keys volume_before, "
          "volume_after, volume_change, max_vertex_shift, max_plane_deviation, max_tolerance, n_faces, "
          "n_moved_faces, n_changed_edges, n_moved_vertices, valid. Raises IndexError for a bad face index, "
          "ValueError for a non-planar face or a bad plane, RuntimeError when the rebuild fails or its checks "
          "do (e.g. a face tangent to a moved face, such as a fillet).");

    m.def("replace_face_planes", &replace_face_planes_py, "shape"_a, "moves"_a, "tol"_a = 1e-6, "max_tol"_a = 0.0,
          "replace_face_plane with a plane per face: `moves` is a list of (face_index, plane_origin, "
          "plane_normal). All the faces move in one rebuild, so neighbouring moved faces are intersected with "
          "each other's new planes. Returns (solid, report) like replace_face_plane.");

    m.def("sew_solid", &sew_solid_impl, "faces"_a, "tol"_a = 1e-6,
          "Sew faces (BRepBuilderAPI_Sewing) into exactly one closed solid holding all of them, oriented "
          "outward and BRepCheck valid; raises RuntimeError otherwise (free or multiple edges, several "
          "shells, dropped faces).");

    m.def("polygon_face", &polygon_face_impl, "points"_a,
          "Planar face from a closed polygon of >=3 points (auto-closed). Divider "
          "faces for make_volumes_from_faces; ports adapy OccBackend.polygon_face.");

    m.def("non_manifold_merge", &non_manifold_merge_impl, "shapes"_a, "tolerance"_a = 1e-6, "glue"_a = true,
          "Non-manifold fuse (BOPAlgo_Builder) keeping coincident faces shared "
          "between adjacent solids rather than dissolving the partition.");

    m.def("imprint_planar_faces", &imprint_planar_faces_impl, "outlines"_a,
          "imprint_curves"_a = std::vector<std::vector<std::array<double, 3>>>(), "tolerance"_a = 1e-6,
          "reuse_outline_edges"_a = true,
          "General-Fuse planar outlines against each other and against imprint_curves "
          "(e.g. beam axes), returning the merged topology as plain data: welded "
          "vertices, shared edges, per-face loops, and sources mapping each input "
          "outline to the faces it became. Ports adapy OccBackend.imprint_planar_faces. With "
          "reuse_outline_edges (the default) a curve segment that runs exactly along outline edges, "
          "corner to corner, is not fused as an edge of its own but reported as the edges those "
          "outline edges became: the same result, without the fuse's most expensive case. False "
          "fuses every segment, as a reference.");

    nb::class_<CurvedImprintResult>(m, "CurvedImprint")
        // Read-only: this is a report, and a caller that could edit it would be
        // editing a record of what the kernel did.
        .def_ro("sub_faces", &CurvedImprintResult::sub_faces)
        .def_ro("curve_edges", &CurvedImprintResult::curve_edges)
        .def_ro("n_split", &CurvedImprintResult::n_split)
        .def_ro("n_errored", &CurvedImprintResult::n_errored)
        .def_ro("n_invalid", &CurvedImprintResult::n_invalid);

    m.def("fit_bspline_face_from_grid", &fit_bspline_face_from_grid_impl, "grid"_a, "tolerance"_a = 1e-6,
          "Fit a B-spline surface through an (nu x nv) point grid and return it as a bounded "
          "face. Approximation first, interpolation if that lands further than tolerance from "
          "the nodes. None on a degenerate grid or a fit that does not converge, so the caller "
          "can fall back rather than ship a surface that misses its own input.");

    m.def("imprint_advanced_faces", &imprint_advanced_faces_impl, "faces"_a, "imprint_curves"_a, "tolerance"_a = 1e-6,
          "Split each face along the imprint curves that touch it (General Fuse), returning "
          "the sub-faces each became and the endpoints of the face-bounding edges each curve "
          "became. The curved-plate counterpart of imprint_planar_faces: that one authors flat "
          "faces from point loops, which cannot describe a curved plate, so this takes faces "
          "already built from their surface and pcurves. "
          "sub_faces[i] EMPTY means face i was NOT imprinted -- nothing touched it, or the fuse "
          "declined -- and the caller should author it whole. It never means the face vanished.");

    m.def("sweep_cut", &adacpp::sweepcut::sweep_cut, "bodies"_a, "lines"_a, "arcs"_a, "fuzzy"_a = 0.0, "glue"_a = 0,
          "absorb"_a = 0.0, "non_destructive"_a = true, "check_inverted"_a = true, "per_cell"_a = false, "heal"_a = 0.0,
          "Conformal general fuse of solid bodies (BREP text each) with cut tools given as data -- "
          "segments [a, b, v] and arcs [a, mid, b, v], each swept along v into a face. Default: the bodies "
          "and all tools in one BOPAlgo_Splitter pass (fuzzy value, glue 0 off / 1 shift / 2 full); overlap "
          "cells thinner than `absorb` belong to their larger owner. per_cell: the bodies are fused first "
          "(BOPAlgo_CellsBuilder), each cell is split on its own by the tools near it (a cell whose split "
          "fails or loses volume stays whole: uncut_cells), and the pieces are glued back into shared faces "
          "(`conformal` is false when that glue would lose volume and the pieces come back unglued). Returns "
          "heal > 0 heals each body first (ShapeFix, small edges, UnifySameDomain; kept only if valid and "
          "volume-preserving; heal_report says what changed). Returns the cells as one BREP compound, the bodies of "
          "every cell (from the history) and each body's "
          "volume before and after.");
    m.def(
        "fuse_conformal",
        [](const std::vector<std::string> &bodies, double fuzzy, int glue, double absorb, double heal) {
            return adacpp::sweepcut::sweep_cut(bodies, {}, {}, fuzzy, glue, absorb, true, true, false, heal);
        },
        "bodies"_a, "fuzzy"_a = 0.0, "glue"_a = 0, "absorb"_a = 0.0, "heal"_a = 0.0,
        "sweep_cut without tools: the bodies fused into conformal cells, with the cell owners and the "
        "per-body volume check.");

    m.def("merge_cells", &merge_cells_impl, "solids"_a, "tolerance"_a = 0.0,
          "Faithful port of topologic Topology::Merge over solids "
          "(BOPAlgo_CellsBuilder + per-operand AddToResult + MakeContainers): "
          "each input solid survives as a cell and every interface becomes one "
          "shared non-manifold face.");

    m.def("face_id", &face_id_impl, "face"_a,
          "Orientation-independent topological identity of a sub-shape "
          "(TShape + Location, matching TopoDS_Shape::IsSame). Two cells "
          "referencing the same shared non-manifold face return the same id; "
          "distinct faces, including a located copy of one, differ.");

    m.def("free_faces", &free_faces_impl, "solids"_a,
          "Faces owned by exactly one solid — the outer envelope (FACE→SOLID "
          "ancestor map over a compound of the cells).");

    m.def("point_in_solid", &point_in_solid_impl, "solid"_a, "point"_a, "tolerance"_a = 1e-6,
          "Classify a point against a solid (BRepClass3d_SolidClassifier). "
          "Returns TopAbs_State as int: IN=0, OUT=1, ON=2, UNKNOWN=3.");

    m.def("center_of_mass", &center_of_mass_impl, "shape"_a,
          "Centre of mass (x,y,z) — volume props for solids, surface props for "
          "shells/faces, linear props otherwise (BRepGProp).");

    m.def("shells", &shells_impl, "shape"_a, "List of shell sub-shapes.");
    m.def("wires", &wires_impl, "shape"_a, "List of wire sub-shapes.");
    m.def("wire_points", &wire_points_impl, "shape"_a,
          "Ordered boundary vertices of a face's outer wire (or a wire), in "
          "connection order — for rebuilding a face as a polygon.");
    m.def("unify_coplanar_faces", &unify_coplanar_faces_impl, "shape"_a,
          "Merge adjacent same-surface (coplanar) faces into single faces "
          "(ShapeUpgrade_UnifySameDomain).");

    m.def("extract_cell_topology", &extract_cell_topology_impl, "shapes"_a, "ids"_a = nb::none(), "probe_rel"_a = 1e-4,
          "normal_samples"_a = 16, "threads"_a = 0,
          "Extract the shared topology of solid cells in parallel as (topo_dict, edge_handles), "
          "matching the ada.hexpipe/cell-topology@1 schema.");

    m.def("classify_points_batch", &classify_points_batch_impl, "solids"_a, "point_lists"_a, "tol"_a = 1e-7,
          "threads"_a = 0,
          "Parallel batched point-in-solid classification (BRepClass3d_SolidClassifier). "
          "Returns one int8 ndarray per solid with TopAbs_State values (IN=0, OUT=1, ON=2, UNKNOWN=3).");

    m.def("balance_sweep_seeds", &balance_sweep_seeds_impl, "n_edges"_a, "base_ndiv"_a, "edge_len"_a, "cell_ids"_a,
          "cell_vols"_a, "cell_rails"_a, "cell_rail_pairs"_a, "cell_sides"_a, "cell_nlmin"_a, "max_rounds"_a = 80,
          "max_cap"_a = 600, "step"_a = 2,
          "Balance hex-sweep edge seed counts across cells, dropping impossible side-face cells and "
          "breaking amplifying feedback cycles via Kosaraju SCC.");

    m.def("vt_on_segment_batch", &vt_on_segment_batch_impl, "rep"_a, "segs"_a, "tol"_a,
          "Batched segment-vertex incidence query: for each segment (s, e), return cluster indices k "
          "(k != s, e) with 0 < t < L and perpendicular distance < tol, sorted by (t, k).");

    m.def("extract_mesh_skin", &extract_mesh_skin_impl, "nodes"_a, "hex_conn"_a, "hex_cids"_a, "wedge_conn"_a,
          "wedge_cids"_a,
          "Extract boundary (skin) faces of a hex8/wedge6 volume mesh, returning centres, outward unit normals, "
          "owner cell ids, and total triangle-fan skin area.");

    m.def("solve_laplace", &solve_laplace_impl, "n_int"_a, "edges_ii"_a, "edges_ib"_a, "deg"_a, "rhs_b"_a,
          "tol"_a = 1e-10, "max_iter"_a = 0,
          "Solve the discrete graph Laplace system deg_i x_i - sum_j x_j = sum_b rhs_b for interior unknowns "
          "(in-place Cholesky for n_int <= 64, CSR Jacobi-PCG for larger systems).");

    m.def("cap_repair", &cap_repair_impl, "quads"_a, "tris"_a, "xy"_a, "fixed_mask"_a, "qmin"_a,
          "Repair low-quality 2D cap mesh elements (worst corner sine < qmin) via pattern-search interior node "
          "smoothing followed by best-diagonal quad-to-triangle splitting.");
}
