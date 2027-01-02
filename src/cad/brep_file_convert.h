// Shared, dep-free B-rep file→file writers (STEP↔IFC), extracted from cad_py_wrap.cpp so BOTH the
// nanobind module AND the OCC-free embind wasm writer (brep_writer_wasm.cpp) call ONE implementation.
// No nanobind / OCC / ifcopenshell — only the native readers (StreamIndex/Resolver, IfcResolver) and
// the dep-free emitters (ifc_emit::BrepEmitter, step_emit::StepBrepEmitter). See ifc_to_glb_stream.h
// for the sibling pattern.
//
// Contents (moved verbatim; `static` → `inline` for the header):
//   shared:    *_header_last_id (the ids a header reserves; the unit it declares: length_unit.h)
//   STEP→IFC:  IfcPath, emit_solid_ifc, emit_spatial_tree, ifc_length_unit_line, ifc_header_block,
//              write_ifc_file_impl
//   IFC→STEP:  step_header_block, emit_solid_step, IfcPath2, emit_step_assembly_tree,
//              write_ifc_to_step_impl
// The STEP->STEP writer is in step_to_step.h. The nanobind file's remaining writers (blobs_to_ifc_impl,
// *_parallel_impl, step_parity_impl) call these via `using namespace adacpp::brep_convert;`.
#pragma once

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <functional>
#include <map>
#include <string>
#include <utility>
#include <vector>

#include "../cadit/step/step_reader.h"
#include "../geom/neutral/ngeom_decode.h"
#include "../geom/neutral/ngeom_profile.h"
#include "length_unit.h"
#include "mem_tune.h"
#include "scope_guards.h"
#include "ifc_emit.h"
#include "ifc_outline.h"
#include "ifc_reader.h"
#include "ifc_transform.h"
#include "step_emit.h"

namespace adacpp::brep_convert {

// Emit ONE solid's IFC into `buf` via `em` (its id counter must be pre-seeded — to a continuous
// running id for the serial path, or to the solid's disjoint id block for the parallel path). Shared
// by both writers. Flat solids (transforms empty) -> one IfcBuildingElementProxy; instanced solids ->
// one IfcRepresentationMap + one IfcMappedItem+IfcCartesianTransformationOperator3D+proxy per world
// placement (geometry shared). Appends every proxy id to `proxies`. guid_solid must be unique per
// solid (guid_number: a flat solid has its id 0, placement k its id 1 + k). Returns how many placements are left out
// because no operator holds them (sheared or flattened): the caller reports them. `counts` gets the root if it is in
// the file.
using IfcPath = std::vector<std::pair<int, std::string>>; // root-first (rep_id, product_name) levels
// The drop reason emit_solid_ifc's callers count its refused placements under.
inline constexpr const char *IFC_PLACEMENT_REFUSED = "placement:sheared-or-flattened";

inline long emit_solid_ifc(adacpp::ifc_emit::BrepEmitter &em, std::string &buf, const adacpp::ngeom::NgeomRoot &root,
                           long sid, uint64_t guid_solid, std::vector<long> &proxies, std::vector<IfcPath> *proxy_paths,
                           adacpp::ifc_emit::BodyCounts &counts) {
    using namespace adacpp::ifc_emit;
    std::string rep_type = "AdvancedBrep";
    // a brep for face sets, else the analytic IFC solid; a surface model for open shells
    const BrepEmitter::Bodies bodies = em.emit_bodies(buf, root, rep_type);
    if (!bodies.solid && !bodies.surface)
        return 0;
    const size_t proxies_before = proxies.size();
    std::vector<long> items;
    for (const long id : {bodies.solid, bodies.surface})
        if (id)
            items.push_back(id);
    // Presentation colour: style the shared solid item so it colours every (mapped) instance. The
    // NgeomRoot already carries the colour resolved by the STEP/IFC reader (has_color/cr/cg/cb/ca) —
    // emit it as IfcStyledItem -> IfcSurfaceStyle -> IfcColourRgb (was dropped; the viewer fell back
    // to grey). Matches adapy's add_colour + the Python streaming writer.
    if (root.has_color) {
        auto R = [](float v) { return adacpp::ifc_emit::ifc_real(v); };
        long col = em.emit_entity(buf, "IfcColourRgb($," + R(root.cr) + "," + R(root.cg) + "," + R(root.cb) + ")");
        long sh = em.emit_entity(buf, "IfcSurfaceStyleShading(#" + std::to_string(col) + "," + R(1.0f - root.ca) + ")");
        long ss = em.emit_entity(buf, "IfcSurfaceStyle($,.BOTH.,(#" + std::to_string(sh) + "))");
        for (const long item : items)
            em.emit_entity(buf, "IfcStyledItem(#" + std::to_string(item) + ",(#" + std::to_string(ss) + "),$)");
    }
    std::string nm = root.id.empty() ? ("solid_" + std::to_string(sid)) : spf::text(root.id);
    auto record = [&](long proxy, size_t k) {
        proxies.push_back(proxy);
        if (proxy_paths)
            proxy_paths->push_back(k < root.instance_paths.size() ? root.instance_paths[k] : IfcPath{});
    };
    // Proxy Name = the solid's own (leaf) product name; the assembly PATH is carried by proxy_paths
    // and emitted as a nested IfcElementAssembly tree by emit_spatial_tree (aligned with the STEP->GLB
    // product tree). Falls back to root.id when there's no path.
    auto leaf_name = [&](size_t k) -> std::string {
        if (k < root.instance_paths.size() && !root.instance_paths[k].empty()) {
            const std::string &ln = root.instance_paths[k].back().second;
            if (!ln.empty())
                return spf::text(ln);
        }
        return nm;
    };
    std::string refs;
    for (const long item : items)
        refs += (refs.empty() ? "(#" : ",#") + std::to_string(item);
    long mrep = em.emit_entity(buf, "IfcShapeRepresentation(#6,'Body','" + rep_type + "'," + refs + "))");
    if (root.transforms.empty()) {
        long pds = em.emit_entity(buf, "IfcProductDefinitionShape($,$,(#" + std::to_string(mrep) + "))");
        long proxy = em.emit_entity(buf, "IfcBuildingElementProxy('" + ifc_guid(guid_number(guid_solid, 0)) + "',$,'" +
                                             leaf_name(0) + "',$,$,#11,#" + std::to_string(pds) + ",$,$)");
        record(proxy, 0);
        counts.count_body(bodies.solid, bodies.surface);
        return 0;
    }
    long repmap = em.emit_entity(buf, "IfcRepresentationMap(#4,#" + std::to_string(mrep) + ")");
    int k = 0;
    long refused = 0;
    for (const auto &T : root.transforms) {
        // A scale in the matrix (a reader folding a file's length unit into it, say) is the operator's Scale: IFC
        // directions are normalised, so scaled axes alone would lose it.
        adacpp::ifc_transform::Operator<float> to;
        if (!adacpp::ifc_transform::operator_of(T, to)) {
            ++refused;
            ++k;
            continue;
        }
        if (to.uniform && std::fabs(to.scales[0] - 1.0f) < 1e-6f)
            to.scales[0] = 1.0f;
        long op =
            adacpp::ifc_transform::write_operator([&](const std::string &body) { return em.emit_entity(buf, body); },
                                                  [](float v) { return ifc_real(v); }, to);
        long mi = em.emit_entity(buf, "IfcMappedItem(#" + std::to_string(repmap) + ",#" + std::to_string(op) + ")");
        long sr = em.emit_entity(buf, "IfcShapeRepresentation(#6,'Body','MappedRepresentation',(#" +
                                          std::to_string(mi) + "))");
        long pds = em.emit_entity(buf, "IfcProductDefinitionShape($,$,(#" + std::to_string(sr) + "))");
        long proxy =
            em.emit_entity(buf, "IfcBuildingElementProxy('" + ifc_guid(guid_number(guid_solid, 1 + (uint64_t) k)) +
                                    "',$,'" + leaf_name(k) + "',$,$,#11,#" + std::to_string(pds) + ",$,$)");
        record(proxy, k);
        ++k;
    }
    if (proxies.size() > proxies_before)
        counts.count_body(bodies.solid, bodies.surface);
    return refused;
}

// Emit the nested IfcElementAssembly tree from per-proxy assembly paths, aligned with the STEP->GLB
// product tree (scene_from_step_stream._group_parent): assembly nodes keyed by the path's REP-ID
// prefix (names repeat across branches), named by product name. The proxy (leaf) is aggregated under
// its deepest assembly via IfcRelAggregates; assemblies nest via IfcRelAggregates; top-level elements
// (top assemblies + path-less proxies) are contained in the storey (#14). `next_id` allocates entity
// ids; appends SPF to `out`.
inline void emit_spatial_tree(std::string &out, const std::function<long()> &next_id, const std::vector<long> &proxies,
                              const std::vector<IfcPath> &paths) {
    using adacpp::ifc_emit::ifc_guid;
    // Generic, domain-neutral spatial hierarchy: each assembly-path level is an IfcSpatialZone (not a
    // building-specific IfcBuildingStorey / element-grouping IfcElementAssembly). Zones nest under the
    // root zone (#12) via IfcRelAggregates; the leaf elements are contained in their deepest zone via
    // IfcRelContainedInSpatialStructure (IfcSpatialZone is a valid IfcSpatialElement RelatingStructure).
    const long ROOT = 12;                           // the header's root IfcSpatialZone (under IfcProject)
    std::map<std::vector<int>, long> zone_id;       // rep-id prefix -> IfcSpatialZone id
    std::map<long, std::vector<long>> agg_children; // parent zone -> child zones (IfcRelAggregates)
    std::map<long, std::vector<long>> contained;    // zone -> contained leaf elements (IfcRelContained…)
    uint64_t aguid = 0xE0000000ull;                 // zone/rel GUID namespace (disjoint from header 0xF.. + proxies)

    for (size_t i = 0; i < proxies.size(); ++i) {
        const IfcPath &path = (i < paths.size()) ? paths[i] : IfcPath{};
        // Intermediate spatial levels = path[0 .. n-2]; path.back() is the solid's own (leaf) product.
        long parent_zone = ROOT;
        std::vector<int> prefix;
        for (size_t d = 0; d + 1 < path.size(); ++d) {
            prefix.push_back(path[d].first);
            auto it = zone_id.find(prefix);
            long zid;
            if (it == zone_id.end()) {
                zid = next_id();
                zone_id[prefix] = zid;
                std::string zn =
                    path[d].second.empty() ? ("zone_" + std::to_string(path[d].first)) : spf::text(path[d].second);
                out += "#" + std::to_string(zid) + "=IFCSPATIALZONE('" + ifc_guid(aguid++) + "',$,'" + zn +
                       "',$,$,#11,$,$,.NOTDEFINED.);\n";
                agg_children[parent_zone].push_back(zid);
            } else {
                zid = it->second;
            }
            parent_zone = zid;
        }
        contained[parent_zone].push_back(proxies[i]);
    }
    for (const auto &[pid, kids] : agg_children) {
        std::string refs = "(";
        for (size_t j = 0; j < kids.size(); ++j)
            refs += (j ? ",#" : "#") + std::to_string(kids[j]);
        refs += ")";
        out += "#" + std::to_string(next_id()) + "=IFCRELAGGREGATES('" + ifc_guid(aguid++) + "',$,$,$,#" +
               std::to_string(pid) + "," + refs + ");\n";
    }
    for (const auto &[zid, kids] : contained) {
        std::string refs = "(";
        for (size_t j = 0; j < kids.size(); ++j)
            refs += (j ? ",#" : "#") + std::to_string(kids[j]);
        refs += ")";
        out += "#" + std::to_string(next_id()) + "=IFCRELCONTAINEDINSPATIALSTRUCTURE('" + ifc_guid(aguid++) +
               "',$,$,$," + refs + ",#" + std::to_string(zid) + ");\n";
    }
}

using adacpp::units::exact_real;
using adacpp::units::length_unit;
using adacpp::units::LengthUnit;

// The last id a header reserves: a writer's own ids start above it, and the parallel writers leave
// references up to it alone when they renumber (their K). #1..#13 are the header block; a
// conversion-based length unit takes three more, so an SI file's ids don't depend on it.
//   IFC:  #14..#16 the conversion-based unit's records.
//   STEP: #14..#18 the assembly root of shared prototypes (`shared_root`: the writer may write one),
//         #19..#21 the conversion-based unit's records, whether or not there is such a root.
inline long ifc_header_last_id(double unit_scale) {
    return length_unit(unit_scale).conversion ? 16 : 13;
}
inline long step_header_last_id(double unit_scale, bool shared_root) {
    return length_unit(unit_scale).conversion ? 21 : shared_root ? 18 : 13;
}

// The #7 length unit and the #8 unit assignment of the IFC header (+ #14..#16, see ifc_header_last_id).
inline std::string ifc_length_unit_line(double unit_scale) {
    const LengthUnit u = length_unit(unit_scale);
    std::string b;
    if (u.conversion)
        b += "#14=IFCDIMENSIONALEXPONENTS(1,0,0,0,0,0,0);\n#15=IFCSIUNIT(*,.LENGTHUNIT.,$,.METRE.);\n"
             "#16=IFCMEASUREWITHUNIT(IFCLENGTHMEASURE(" +
             exact_real(u.factor) + "),#15);\n#7=IFCCONVERSIONBASEDUNIT(#14,.LENGTHUNIT.,'" + u.ifc_name + "',#16);\n";
    else
        b += std::string("#7=IFCSIUNIT(*,.LENGTHUNIT.,") + u.si_prefix + ",.METRE.);\n";
    // #5 is the plane angle unit (radians; ifc_header_block): without one a reader may take
    // IfcRevolvedAreaSolid.Angle in degrees, and a pipe elbow then sweeps the wrong way.
    return b + "#8=IFCUNITASSIGNMENT((#7,#5));\n";
}

// Shared IFC header + spatial block (ids #1..ifc_header_last_id). schema = "IFC4X3_ADD2" | "IFC4".
inline std::string ifc_header_block(const std::string &schema, double unit_scale) {
    using adacpp::ifc_emit::ifc_guid;
    std::string b;
    b += "ISO-10303-21;\nHEADER;\nFILE_DESCRIPTION((''),'2;1');\n";
    b += "FILE_NAME('','',(''),(''),'adacpp','','');\nFILE_SCHEMA(('" + schema + "'));\nENDSEC;\nDATA;\n";
    // Generic, domain-neutral spatial hierarchy: IfcProject -> a root IfcSpatialZone (#12), aggregated
    // by IfcRelAggregates (#13). Assembly-path levels become nested IfcSpatialZones under #12 and the
    // leaf elements are contained in their deepest zone (emit_spatial_tree). No building semantics.
    // Reserved header ids: keep in sync with ifc_header_last_id.
    b += "#1=IFCCARTESIANPOINT((0.,0.,0.));\n#2=IFCDIRECTION((0.,0.,1.));\n#3=IFCDIRECTION((1.,0.,0.));\n"
         "#4=IFCAXIS2PLACEMENT3D(#1,#2,#3);\n#5=IFCSIUNIT(*,.PLANEANGLEUNIT.,$,.RADIAN.);\n"
         "#6=IFCGEOMETRICREPRESENTATIONCONTEXT($,'Model',3,1.E-5,#4,$);\n";
    b += ifc_length_unit_line(unit_scale);
    b += "#9=IFCPROJECT('" + ifc_guid(0xF0000001ull) + "',$,'adacpp model',$,$,$,$,(#6),#8);\n";
    b += "#10=IFCAXIS2PLACEMENT3D(#1,$,$);\n#11=IFCLOCALPLACEMENT($,#10);\n";
    b += "#12=IFCSPATIALZONE('" + ifc_guid(0xF0000002ull) + "',$,'Model',$,$,#11,$,$,.NOTDEFINED.);\n";
    b += "#13=IFCRELAGGREGATES('" + ifc_guid(0xF0000005ull) + "',$,$,$,#9,(#12));\n";
    return b;
}

// Phase 2 STEP->IFC file writer: drives the native reader (StreamIndex/Resolver) + the dep-free
// ifc_emit::BrepEmitter. Lives here (not in ifc_emit.h) so the emitter header stays reader-free.
// Streams to disk per chunk; bounds parse_cache_ (single-threaded -> safe per fc37d71).
inline adacpp::ifc_emit::FileStats write_ifc_file_impl(const std::string &in_path, const std::string &out_path,
                                                       const std::string &schema, double deflection, double angular_deg,
                                                       long max_solids) {
    using namespace adacpp::ifc_emit;
    FileStats fs;
    adacpp::prof::StepProfiler prof("stream_step_to_ifc(st)");
    auto idx = adacpp::step::StreamIndex::from_file(in_path);
    prof.phase("scan_index");
    adacpp::step::Resolver r(idx);
    r.build_metadata(idx.lists);
    r.enable_parse_cache_bounding();
    fs.unit_scale = r.unit_scale();
    prof.phase("metadata");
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
    buf += ifc_header_block(schema, r.unit_scale());
    BrepEmitter em(100, nullptr, deflection, angular_deg);
    std::vector<long> proxies;
    std::vector<IfcPath> proxy_paths;
    long refused = 0;
    adacpp::ngeom::TurnedLoops loops;
    std::map<std::string, long> lost; // see Resolver::lost_places
    for (long sid : idx.lists.roots) {
        if (max_solids > 0 && fs.solids_in >= max_solids)
            break;
        adacpp::ngeom::NgeomRoot root = r.resolve_root(sid);
        ++fs.solids_in;
        loops.add(root.loops);
        prof.solid(root.faces.size());
        refused += emit_solid_ifc(em, buf, root, sid, (uint64_t) fs.solids_in, proxies, &proxy_paths, fs);
        for (const auto &[why, n] : r.lost_places(sid))
            lost[why] += n;
        r.clear_geom_cache();
        flush(false);
    }
    prof.phase("resolve+emit");
    emit_spatial_tree(buf, [&]() { return em.alloc_id(); }, proxies, proxy_paths);
    buf += "ENDSEC;\nEND-ISO-10303-21;\n";
    flush(true);
    std::fclose(fp);
    fp = nullptr;
    prof.phase("spatial_tree+write");
    fs.solids_in -= fs.surfaces_only;
    fs.edges_straightened = r.straight_edges();
    fs.geom = em.stats();
    fs.geom.note_loops(loops);
    for (const auto &[why, n] : lost)
        fs.geom.count(why, n);
    if (refused)
        fs.geom.drop_reasons[IFC_PLACEMENT_REFUSED] += refused;
    return fs;
}

// AP242 STEP header + shared context block (ids #1..#13, and #19..#21 for a conversion-based length
// unit: see step_header_last_id). The #8 uncertainty is a length in unit #5, so it is 1e-6 of the unit
// the coordinates are in, whichever that is.
inline std::string step_header_block(double unit_scale) {
    const LengthUnit u = length_unit(unit_scale);
    std::string b;
    b += "ISO-10303-21;\nHEADER;\nFILE_DESCRIPTION(('adacpp native STEP->STEP'),'2;1');\n";
    b += "FILE_NAME('','',(''),(''),'adacpp','','');\n";
    b += "FILE_SCHEMA(('AP242_MANAGED_MODEL_BASED_3D_ENGINEERING_MIM_LF { 1 0 10303 442 1 1 4 }'));\n";
    b += "ENDSEC;\nDATA;\n";
    b += "#1=APPLICATION_CONTEXT('managed model based 3d engineering');\n";
    b += "#2=APPLICATION_PROTOCOL_DEFINITION('international standard',"
         "'ap242_managed_model_based_3d_engineering_mim_lf',2014,#1);\n";
    b += "#3=PRODUCT_CONTEXT('',#1,'mechanical');\n#4=PRODUCT_DEFINITION_CONTEXT('part definition',#1,'design');\n";
    if (u.conversion)
        b += "#19=DIMENSIONAL_EXPONENTS(1.,0.,0.,0.,0.,0.,0.);\n#20=(LENGTH_UNIT()NAMED_UNIT(*)SI_UNIT($,.METRE.));\n"
             "#21=LENGTH_MEASURE_WITH_UNIT(LENGTH_MEASURE(" +
             exact_real(u.factor) + "),#20);\n#5=(CONVERSION_BASED_UNIT('" + u.step_name +
             "',#21)LENGTH_UNIT()NAMED_UNIT(#19));\n";
    else
        b += std::string("#5=(LENGTH_UNIT()NAMED_UNIT(*)SI_UNIT(") + u.si_prefix + ",.METRE.));\n";
    b += "#6=(NAMED_UNIT(*)PLANE_ANGLE_UNIT()SI_UNIT($,.RADIAN.));\n";
    b += "#7=(NAMED_UNIT(*)SI_UNIT($,.STERADIAN.)SOLID_ANGLE_UNIT());\n";
    b += "#8=UNCERTAINTY_MEASURE_WITH_UNIT(LENGTH_MEASURE(1.E-6),#5,'distance_accuracy_value','edge/vertex');\n";
    b += "#9=(GEOMETRIC_REPRESENTATION_CONTEXT(3)GLOBAL_UNCERTAINTY_ASSIGNED_CONTEXT((#8))"
         "GLOBAL_UNIT_ASSIGNED_CONTEXT((#5,#6,#7))REPRESENTATION_CONTEXT('Context','3D'));\n";
    b += "#10=CARTESIAN_POINT('',(0.,0.,0.));\n#11=DIRECTION('',(0.,0.,1.));\n#12=DIRECTION('',(1.,0.,0.));\n";
    b += "#13=AXIS2_PLACEMENT_3D('',#10,#11,#12);\n";
    return b;
}

// The records that make a representation the shape of a new part: PRODUCT, PRODUCT_DEFINITION_FORMATION,
// PRODUCT_DEFINITION, PRODUCT_DEFINITION_SHAPE, SHAPE_DEFINITION_REPRESENTATION. The texts are SPF text. Returns
// the PRODUCT_DEFINITION.
inline long emit_step_product(adacpp::step_emit::StepBrepEmitter &em, std::string &buf, long rep,
                              const std::string &product_id, const std::string &name,
                              const std::string &description = "") {
    long product = em.emit_entity(buf, "PRODUCT('" + product_id + "','" + name + "','" + description + "',(#3))");
    long pdf = em.emit_entity(buf, "PRODUCT_DEFINITION_FORMATION('','',#" + std::to_string(product) + ")");
    long pd = em.emit_entity(buf, "PRODUCT_DEFINITION('design','',#" + std::to_string(pdf) + ",#4)");
    long pds = em.emit_entity(buf, "PRODUCT_DEFINITION_SHAPE('','',#" + std::to_string(pd) + ")");
    em.emit_entity(buf, "SHAPE_DEFINITION_REPRESENTATION(#" + std::to_string(pds) + ",#" + std::to_string(rep) + ")");
    return pd;
}

// The kinds of representation: of B-reps only, of surface models only, and of anything.
constexpr const char *STEP_BREP_REP = "ADVANCED_BREP_SHAPE_REPRESENTATION",
                     *STEP_SURFACE_REP = "MANIFOLD_SURFACE_SHAPE_REPRESENTATION",
                     *STEP_SHAPE_REP = "SHAPE_REPRESENTATION";

// How a solid is written that has a definition as well as faces.
struct StepForms {
    // False: an extrusion as its faces, in which every reader finds a solid. True: as its definition, an
    // EXTRUDED_AREA_SOLID, if it has no voids and its placement is a rotation and a move.
    bool native_solids = false;
    // Why the solid isn't quite the one in the source, whichever way it is written; null: nothing the reader knows of.
    const char *misfit = nullptr;
    // out: why the last solid isn't written as exact faces though they were asked for, or isn't quite the one in the
    // source; each of these once
    std::vector<std::string> why;
    // out: what the last body is written as, a definition being a solid too
    bool solid = false, surface = false, definition = false;
};

// The solids of a file that aren't written as exact faces. All of them are in it, so nothing of this is a drop reason.
struct StepFormCounts {
    // Those written as their definition, by its entity type: many readers open B-reps only.
    std::map<std::string, long> not_brep;
    // Why an extrusion is a definition, or may not pass as a valid solid, though its exact faces were asked for; and
    // why a solid isn't quite the one in the source. A solid with two reasons counts under both.
    std::map<std::string, long> not_exact;

    void add(const StepFormCounts &o) {
        for (const auto &[type, n] : o.not_brep)
            not_brep[type] += n;
        for (const auto &[why, n] : o.not_exact)
            not_exact[why] += n;
    }
};

// One solid's part of these counts, over all its placements.
class StepFormOfSolid {
public:
    void placed(bool brep, const std::vector<std::string> &why) {
        defined_ = defined_ || !brep;
        for (const std::string &w : why)
            if (std::find(why_.begin(), why_.end(), w) == why_.end())
                why_.push_back(w);
    }
    void count(const adacpp::ngeom::NgeomRoot &root, StepFormCounts &counts) const {
        if (defined_)
            ++counts.not_brep[root.extrusion ? "EXTRUDED_AREA_SOLID"
                              : root.revolve ? "REVOLVED_AREA_SOLID"
                              : root.sweep   ? "SWEPT_DISK_SOLID"
                              : root.sphere  ? "CSG_SOLID"
                                             : "BOOLEAN_RESULT"];
        for (const std::string &w : why_)
            ++counts.not_exact[w];
    }

private:
    bool defined_ = false;
    std::vector<std::string> why_;
};

// Emit the geometry of one solid (baked by `em`'s transform), named `nm` (SPF text), and return its items: the
// EXTRUDED_AREA_SOLID, ..., or a MANIFOLD_SOLID_BREP for each separate piece, and a SHELL_BASED_SURFACE_MODEL last if
// the source has open shells. `rep_kw` receives the kind of representation that holds them. None if nothing can be
// written: then `buf` is as before and the reason is counted. `forms`: which solids to write as their faces, why some
// aren't, and what was written.
inline std::vector<long> emit_solid_items(adacpp::step_emit::StepBrepEmitter &em, std::string &buf,
                                          const adacpp::ngeom::NgeomRoot &root, const std::string &nm,
                                          const char *&rep_kw, StepForms &forms) {
    const size_t before = buf.size();
    long solid = 0;
    std::vector<long> solids;
    rep_kw = STEP_BREP_REP;
    forms.why.clear();
    forms.solid = forms.surface = forms.definition = false;
    auto because = [&](const char *what) {
        forms.why.push_back(std::string(root.extrusion ? "extrusion:"
                                        : root.revolve ? "revolve:"
                                        : root.sweep   ? "sweep:"
                                                       : "boolean:") +
                            what);
    };
    if (root.extrusion) {
        bool hollow = root.extrusion->profile && root.extrusion->profile->bounds.size() > 1;
        const char *why = nullptr;
        bool define = em.tf_rigid() && !hollow && forms.native_solids;
        if (!define) {
            const char *refused = nullptr;
            solid = em.emit_extrusion_brep(buf, *root.extrusion, nm, refused);
            define = refused && !solid;
            why = refused;
        }
        if (define) {
            solid = em.emit_extrusion(buf, *root.extrusion, nm);
            if (em.places_definitions())
                rep_kw = STEP_SHAPE_REP;
        }
        if (why && !forms.native_solids)
            because(why);
    } else if (root.revolve) { // a mirror or an equal scale goes into the definition, else a B-rep
        bool brep = false;
        solid = em.emit_revolve(buf, *root.revolve, nm, &brep);
        if (!brep)
            rep_kw = STEP_SHAPE_REP;
    } else if (root.sweep) { // disk/annulus of arcs -> SWEPT_DISK_SOLID, any other section -> a B-rep
        bool brep = false;
        solid = em.emit_sweep(buf, *root.sweep, nm, &brep);
        if (!brep)
            rep_kw = STEP_SHAPE_REP;
    } else if (root.sphere) { // CSG sphere primitive
        solid = em.emit_sphere(buf, *root.sphere, nm);
        rep_kw = STEP_SHAPE_REP;
    } else if (root.boolean) { // CSG tree (BOOLEAN_RESULT), preserved not evaluated
        solid = em.emit_boolean(buf, *root.boolean);
        rep_kw = STEP_SHAPE_REP;
    } else {
        step_emit::StepBrepEmitter::Bodies bodies = em.emit_bodies(buf, root.faces, root.shells, nm);
        solids = std::move(bodies.solids);
        forms.solid = !solids.empty();
        forms.surface = bodies.surface != 0;
        if (forms.surface) {
            rep_kw = forms.solid ? STEP_SHAPE_REP : STEP_SURFACE_REP;
            solids.push_back(bodies.surface);
        }
    }
    if (forms.misfit)
        because(forms.misfit);
    if (em.take_curves_as_polygons())
        because("outline-is-a-polygon");
    if (solid) {
        solids.push_back(solid);
        forms.solid = true;
        forms.definition = rep_kw == STEP_SHAPE_REP;
    }
    if (solids.empty()) {
        // Take back what was written before it failed (a boolean's first operand, a B-rep's surfaces): the
        // caller goes on numbering from where this solid began, so those records would share their ids with
        // the next solid's.
        buf.resize(before);
        em.solid_skipped(adacpp::brep_emit::skip_reason(root));
    }
    return solids;
}

// Emit one solid instance (geometry baked by `em`'s transform) as a self-contained AP242 part:
// MANIFOLD_SOLID_BREP / EXTRUDED_AREA_SOLID -> (ADVANCED_BREP_)SHAPE_REPRESENTATION (placement #13,
// context #9) -> PRODUCT chain -> SHAPE_DEFINITION_REPRESENTATION. Returns true if a solid was emitted.
// Returns the leaf PRODUCT_DEFINITION id (0 on failure) so the caller can hang a NEXT_ASSEMBLY_USAGE_
// OCCURRENCE assembly tree off it; treat nonzero as success. `rep_out` (optional) receives the id of
// the solid's SHAPE_REPRESENTATION — the mapped-instance emitter needs it as the CDSR child rep.
// `solids_out` (optional) receives the ids of the solid geometry items themselves (the EXTRUDED_AREA_SOLID, ...,
// or a MANIFOLD_SOLID_BREP for each separate piece) — the presentation-colour emitter styles those items.
// `forms` as in emit_solid_items; `brep_out` (optional): whether they are faces, and no definition.
inline long emit_solid_step(adacpp::step_emit::StepBrepEmitter &em, std::string &buf,
                            const adacpp::ngeom::NgeomRoot &root, long sid, long *rep_out,
                            std::vector<long> *solids_out, StepForms &forms, bool *brep_out = nullptr) {
    std::string nm = root.id.empty() ? ("solid_" + std::to_string(sid)) : spf::text(root.id);
    const char *rep_kw = nullptr;
    std::vector<long> solids = emit_solid_items(em, buf, root, nm, rep_kw, forms);
    if (brep_out)
        *brep_out = !forms.definition;
    if (solids.empty())
        return 0;
    std::string items = "(#13";
    for (const long s : solids)
        items += ",#" + std::to_string(s);
    if (solids_out)
        *solids_out = std::move(solids);
    long rep = em.emit_entity(buf, std::string(rep_kw) + "('" + nm + "'," + items + "),#9)");
    if (rep_out)
        *rep_out = rep;
    return emit_step_product(em, buf, rep, nm, nm);
}

// AP242 presentation colour for a surface: COLOUR_RGB -> FILL_AREA_STYLE_COLOUR -> ... ->
// PRESENTATION_STYLE_ASSIGNMENT, matching adapy's Python ap242_stream writer (_emit_color) so downstream consumers
// see the same records. A transparent one (alpha < 1) gets a SURFACE_STYLE_RENDERING_WITH_PROPERTIES beside its
// fill. Returns the PRESENTATION_STYLE_ASSIGNMENT, which any number of items can use.
inline long emit_step_style(adacpp::step_emit::StepBrepEmitter &em, std::string &buf, double r, double g, double b,
                            double alpha = 1.0) {
    using adacpp::ifc_emit::ifc_real;
    auto ref = [](long id) { return "#" + std::to_string(id); };
    long col = em.emit_entity(buf, "COLOUR_RGB(''," + ifc_real(r) + "," + ifc_real(g) + "," + ifc_real(b) + ")");
    long fac = em.emit_entity(buf, "FILL_AREA_STYLE_COLOUR(''," + ref(col) + ")");
    long fas = em.emit_entity(buf, "FILL_AREA_STYLE('',(" + ref(fac) + "))");
    long ssfa = em.emit_entity(buf, "SURFACE_STYLE_FILL_AREA(" + ref(fas) + ")");
    std::string styles = ref(ssfa);
    if (alpha < 1.0) {
        long t = em.emit_entity(buf, "SURFACE_STYLE_TRANSPARENT(" + ifc_real(1.0 - alpha) + ")");
        styles += "," + ref(em.emit_entity(buf, "SURFACE_STYLE_RENDERING_WITH_PROPERTIES(.NORMAL_SHADING.," + ref(col) +
                                                    ",(" + ref(t) + "))"));
    }
    long sss = em.emit_entity(buf, "SURFACE_SIDE_STYLE('',(" + styles + "))");
    long ssu = em.emit_entity(buf, "SURFACE_STYLE_USAGE(.BOTH.," + ref(sss) + ")");
    return em.emit_entity(buf, "PRESENTATION_STYLE_ASSIGNMENT((" + ref(ssu) + "))");
}

// The STYLED_ITEM that gives a geometry item a style. Its caller collects them for step_color_trailer.
inline long emit_step_styled(adacpp::step_emit::StepBrepEmitter &em, std::string &buf, long style, long item_id) {
    return em.emit_entity(buf,
                          "STYLED_ITEM('color',(#" + std::to_string(style) + "),#" + std::to_string(item_id) + ")");
}

// Both, for an item with a style of its own.
inline long emit_step_color(adacpp::step_emit::StepBrepEmitter &em, std::string &buf, long item_id, float r, float g,
                            float b) {
    const long style = emit_step_style(em, buf, r, g, b);
    return emit_step_styled(em, buf, style, item_id);
}

// The one-per-file presentation trailer over every STYLED_ITEM (context #9). No-op when empty.
inline void step_color_trailer(adacpp::step_emit::StepBrepEmitter &em, std::string &buf,
                               const std::vector<long> &styled_ids) {
    if (styled_ids.empty())
        return;
    std::string refs = "(";
    for (size_t i = 0; i < styled_ids.size(); ++i)
        refs += (i ? ",#" : "#") + std::to_string(styled_ids[i]);
    refs += ")";
    em.emit_entity(buf, "MECHANICAL_DESIGN_GEOMETRIC_PRESENTATION_REPRESENTATION(''," + refs + ",#9)");
}

// The colours of a file: every one written once, before the first item that has it.
class StepColours {
public:
    void add(adacpp::step_emit::StepBrepEmitter &em, std::string &buf, const std::array<float, 4> &rgba, long item_id) {
        long &style = styles_[rgba];
        if (!style) {
            auto exact = [&](int k) { return std::round(rgba[k] * 1e6) / 1e6; }; // not a float's 0.200000003
            style = emit_step_style(em, buf, exact(0), exact(1), exact(2), exact(3));
        }
        styled_.push_back(emit_step_styled(em, buf, style, item_id));
    }
    // After the last item.
    void finish(adacpp::step_emit::StepBrepEmitter &em, std::string &buf) const {
        step_color_trailer(em, buf, styled_);
    }

private:
    std::map<std::array<float, 4>, long> styles_;
    std::vector<long> styled_;
};

// ---------------------------------------------------------------------------------------------
// AP242 mapped (shared-prototype) instancing for the writer of NGEOM records, which come with world transforms only.
// The STEP->STEP writer has the products and links of its source, and writes those (step_to_step.h).
//
// When a solid is placed N>1 times, the baked form serialises its full B-rep N times. A file with many
// placements of few solids then grows with the number of placements: at three for each solid it has more
// than twice the faces and the bytes of the IFC writer's IfcMappedItem form, which has each solid once
// and a small record for each placement. The STEP counterpart chosen here is the standard AP242
// assembly-instancing pattern (NOT REPRESENTATION_MAP/MAPPED_ITEM), because it is the exact pattern
// BOTH downstream native readers already parse (adapy stream_reader.py
// _build_transform_map and the C++ Resolver::build_transform_map — validated against OCC to 1e-9):
//
//   prototype geometry  ->  ADVANCED_BREP_SHAPE_REPRESENTATION  (child rep, emitted ONCE, local frame)
//   per placement k:        AXIS2_PLACEMENT_3D A_k (the world transform)
//                           ITEM_DEFINED_TRANSFORMATION('','',#13, A_k)     (#13 = identity axis,
//                               an item of the child rep, so T_edge = inv(I) * M(A_k) = world)
//                           ( REPRESENTATION_RELATIONSHIP('','',child_rep, WORLD_REP)
//                             REPRESENTATION_RELATIONSHIP_WITH_TRANSFORMATION(IDT)
//                             SHAPE_REPRESENTATION_RELATIONSHIP() )
//                           NEXT_ASSEMBLY_USAGE_OCCURRENCE(ROOT_PD, leaf_pd)
//                           PRODUCT_DEFINITION_SHAPE('','',NAUO)
//                           CONTEXT_DEPENDENT_SHAPE_REPRESENTATION(rr_complex, pds_nauo)
//
// The readers hang edges directly off the geometry rep when no standalone SRR exists (the
// "box_comp-style" fallback), so no placement SHAPE_REPRESENTATION per prototype is needed. The
// shared parent ("world") rep + root product block is emitted once by the caller; A_k axes must be
// listed among its items for schema validity (OCC and the native readers all accept the file, and
// third-party consumers expect ITEM_DEFINED_TRANSFORMATION items to belong to the related reps).
// ---------------------------------------------------------------------------------------------

// Rigidity gate for a per-instance world transform (column-major glTF float[16]): AXIS2_PLACEMENT_3D
// can only carry a proper rigid motion (orthonormal, det=+1). Scaled / sheared / mirrored instances
// must stay on the baked path.
inline bool instance_tf_rigid(const std::array<float, 16> &M) {
    const double x[3] = {M[0], M[1], M[2]}, y[3] = {M[4], M[5], M[6]}, z[3] = {M[8], M[9], M[10]};
    auto dot = [](const double *a, const double *b) { return a[0] * b[0] + a[1] * b[1] + a[2] * b[2]; };
    const double tol = 1e-4;
    if (std::abs(dot(x, x) - 1.0) > tol || std::abs(dot(y, y) - 1.0) > tol || std::abs(dot(z, z) - 1.0) > tol)
        return false;
    if (std::abs(dot(x, y)) > tol || std::abs(dot(y, z)) > tol || std::abs(dot(x, z)) > tol)
        return false;
    const double c[3] = {x[1] * y[2] - x[2] * y[1], x[2] * y[0] - x[0] * y[2], x[0] * y[1] - x[1] * y[0]};
    return dot(c, z) > 0.0; // right-handed (det=+1); AXIS2's y is always z cross x
}

// True when `root` should be written as ONE shared prototype + per-placement references. Restricted
// to multi-instance B-REP solids with all-rigid placements: analytic solids (extrusion/revolve/...)
// are emitted under a plain SHAPE_REPRESENTATION, which adapy's pure-Python stream reader does not
// classify as a geometry rep (its scanner only maps ADVANCED_BREP_SHAPE_REPRESENTATION items to
// solids) — those keep the cheap per-instance baked form so no reader loses instances.
inline bool step_mapped_eligible(const adacpp::ngeom::NgeomRoot &root) {
    if (root.extrusion || root.revolve || root.sweep || root.sphere || root.boolean)
        return false;
    if (root.faces.empty() || root.transforms.size() < 2)
        return false;
    for (const auto &T : root.transforms)
        if (!instance_tf_rigid(T))
            return false;
    return true;
}

// Escape hatch: force the pre-instancing behaviour (every placement fully baked).
inline bool step_bake_instances_forced() {
    const char *e = std::getenv("ADACPP_STEP_BAKE_INSTANCES");
    return e && *e && *e != '0';
}

// The AXIS2_PLACEMENT_3D of a rigid placement, column-major.
template <class T>
long emit_step_axis(adacpp::step_emit::StepBrepEmitter &em, std::string &buf, const std::array<T, 16> &M) {
    auto triple = [&](const char *kw, int at) {
        using adacpp::ifc_emit::ifc_real;
        return "#" + std::to_string(em.emit_entity(buf, std::string(kw) + "('',(" + ifc_real(M[at]) + "," +
                                                            ifc_real(M[at + 1]) + "," + ifc_real(M[at + 2]) + "))"));
    };
    const std::string at = triple("CARTESIAN_POINT", 12), z = triple("DIRECTION", 8), x = triple("DIRECTION", 0);
    return em.emit_entity(buf, "AXIS2_PLACEMENT_3D(''," + at + "," + z + "," + x + ")");
}

// Emit the per-placement reference records for a prototype already written by emit_solid_step
// (identity transform): one AXIS2 + IDT + complex-RR + NAUO + PDS + CDSR per world transform.
// `rep_id`/`leaf_pd` are the prototype's rep and PRODUCT_DEFINITION; `root_pd_id`/`world_rep_id`/
// `identity_axis_id` are the caller's shared assembly-root PD, world rep and identity AXIS2 (#13).
// `sid` seeds unique NAUO occurrence ids. Each instance's AXIS2 id is appended to `axis_ids_out` so
// the caller can list them among the world rep's items.
inline void emit_step_mapped_instances(adacpp::step_emit::StepBrepEmitter &em, std::string &buf, long rep_id,
                                       long leaf_pd, const std::string &nm, long sid,
                                       const std::vector<std::array<float, 16>> &transforms, long root_pd_id,
                                       long world_rep_id, long identity_axis_id, std::vector<long> &axis_ids_out) {
    auto ref = [](long id) { return "#" + std::to_string(id); };
    int k = 0;
    for (const auto &T : transforms) {
        long axis = emit_step_axis(em, buf, T);
        long idt =
            em.emit_entity(buf, "ITEM_DEFINED_TRANSFORMATION('',''," + ref(identity_axis_id) + "," + ref(axis) + ")");
        long rr = em.emit_entity(buf, "(REPRESENTATION_RELATIONSHIP('',''," + ref(rep_id) + "," + ref(world_rep_id) +
                                          ")REPRESENTATION_RELATIONSHIP_WITH_TRANSFORMATION(" + ref(idt) +
                                          ")SHAPE_REPRESENTATION_RELATIONSHIP())");
        std::string occ = "i" + std::to_string(sid) + "_" + std::to_string(k);
        long nauo = em.emit_entity(buf, "NEXT_ASSEMBLY_USAGE_OCCURRENCE('" + occ + "','" + nm + "',''," +
                                            ref(root_pd_id) + "," + ref(leaf_pd) + ",$)");
        long pds = em.emit_entity(buf, "PRODUCT_DEFINITION_SHAPE('',''," + ref(nauo) + ")");
        em.emit_entity(buf, "CONTEXT_DEPENDENT_SHAPE_REPRESENTATION(" + ref(rr) + "," + ref(pds) + ")");
        axis_ids_out.push_back(axis);
        ++k;
    }
}

struct StepLinkText { // SPF text
    std::string id, name, description, designator;
};

// The full occurrence of a part in an assembly: NEXT_ASSEMBLY_USAGE_OCCURRENCE + PRODUCT_DEFINITION_SHAPE +
// ITEM_DEFINED_TRANSFORMATION + complex REPRESENTATION_RELATIONSHIP(child_rep, parent_rep) +
// CONTEXT_DEPENDENT_SHAPE_REPRESENTATION. It places `child_axis` on `parent_axis`. A child with no representation
// (defensive; shouldn't happen) gets the bare NEXT_ASSEMBLY_USAGE_OCCURRENCE.
inline void emit_step_link(adacpp::step_emit::StepBrepEmitter &em, std::string &buf, const StepLinkText &text,
                           long parent_pd, long parent_rep, long child_pd, long child_rep, long child_axis,
                           long parent_axis) {
    auto ref = [](long id) { return "#" + std::to_string(id); };
    const std::string designator = text.designator.empty() ? "$" : "'" + text.designator + "'";
    long id = em.emit_entity(buf, "NEXT_ASSEMBLY_USAGE_OCCURRENCE('" + text.id + "','" + text.name + "','" +
                                      text.description + "'," + ref(parent_pd) + "," + ref(child_pd) + "," +
                                      designator + ")");
    if (!child_rep)
        return;
    long pds = em.emit_entity(buf, "PRODUCT_DEFINITION_SHAPE('',''," + ref(id) + ")");
    long idt =
        em.emit_entity(buf, "ITEM_DEFINED_TRANSFORMATION('',''," + ref(child_axis) + "," + ref(parent_axis) + ")");
    long rr = em.emit_entity(buf, "(REPRESENTATION_RELATIONSHIP('',''," + ref(child_rep) + "," + ref(parent_rep) +
                                      ")REPRESENTATION_RELATIONSHIP_WITH_TRANSFORMATION(" + ref(idt) +
                                      ")SHAPE_REPRESENTATION_RELATIONSHIP())");
    em.emit_entity(buf, "CONTEXT_DEPENDENT_SHAPE_REPRESENTATION(" + ref(rr) + "," + ref(pds) + ")");
}

// Emit a NEXT_ASSEMBLY_USAGE_OCCURRENCE assembly tree from per-leaf (product_definition, rep,
// path): each intermediate path level becomes an assembly PRODUCT with its OWN (empty, identity-
// axis) SHAPE_REPRESENTATION, and every parent->child link is the full AP242 occurrence record —
// NAUO + PRODUCT_DEFINITION_SHAPE + identity ITEM_DEFINED_TRANSFORMATION + complex
// REPRESENTATION_RELATIONSHIP(child_rep, parent_rep) + CONTEXT_DEPENDENT_SHAPE_REPRESENTATION —
// the STEP counterpart of emit_spatial_tree and the exact pattern adapy's ap242_stream writer
// emits. The CDSR/RR records matter: without them OCC's STEP reader finds no geometry under the
// (shapeless) assembly products and transfers an empty model; with them both native stream
// readers ALSO recover the assembly paths. Placements stay baked into the leaf geometry
// (identity occurrence transforms). `identity_axis_id` is the shared header AXIS2 (#13).
using IfcPath2 = std::vector<std::pair<int, std::string>>;

// The leaves (written solids) and their paths, kept until the tree is written at the end of the file. The
// levels above a leaf are stored once for all the leaves that share them: whole paths, each with its own
// copy of every level's name, came to more than the rest of what the writer keeps per solid.
class StepAssemblyLeaves {
public:
    struct Level {
        int parent; // index in levels(), -1 at the top
        int id;     // the path's own number for it
        std::string name;
    };
    struct Leaf {
        long pd, rep; // PRODUCT_DEFINITION, and SHAPE_REPRESENTATION (the CDSR child rep)
        int parent;   // index in levels(), -1 for a leaf in no assembly
        std::string name;
    };

    void add(long pd, long rep, const IfcPath2 *path) {
        int parent = -1;
        for (size_t d = 0; path && d + 1 < path->size(); ++d) {
            const auto &[id, name] = (*path)[d];
            const auto [it, is_new] = index_.try_emplace({parent, id}, static_cast<int>(levels_.size()));
            if (is_new)
                levels_.push_back({parent, id, name});
            parent = it->second;
        }
        // the name is only written on the link to a parent
        leaves_.push_back({pd, rep, parent, parent < 0 ? std::string() : path->back().second});
    }
    const std::vector<Level> &levels() const {
        return levels_;
    }
    const std::vector<Leaf> &leaves() const {
        return leaves_;
    }

private:
    std::vector<Level> levels_;
    std::vector<Leaf> leaves_;
    std::map<std::pair<int, int>, int> index_; // (parent, id) -> level
};

// `flush` is called after every leaf, so that the tree's text needn't be in memory at once.
template <class Flush>
void emit_step_assembly_tree(adacpp::step_emit::StepBrepEmitter &em, std::string &buf, const StepAssemblyLeaves &tree,
                             Flush &&flush, long identity_axis_id = 13) {
    auto ref = [](long id) { return "#" + std::to_string(id); };
    struct AsmNode {
        long pd = 0, rep = 0;
    };
    std::vector<AsmNode> nodes(tree.levels().size()); // written when the first leaf below needs them
    auto write_node = [&](const StepAssemblyLeaves::Level &level) -> AsmNode {
        std::string nm = level.name.empty() ? ("asm_" + std::to_string(level.id)) : spf::text(level.name);
        AsmNode n;
        n.rep = em.emit_entity(buf, "SHAPE_REPRESENTATION('" + nm + "',(" + ref(identity_axis_id) + "),#9)");
        n.pd = emit_step_product(em, buf, n.rep, nm, nm);
        return n;
    };
    auto link = [&](const AsmNode &parent, long child_pd, long child_rep, const std::string &nm) {
        emit_step_link(em, buf, {"", spf::text(nm)}, parent.pd, parent.rep, child_pd, child_rep, identity_axis_id,
                       identity_axis_id);
    };
    std::vector<int> above; // the leaf's levels, deepest first
    for (const StepAssemblyLeaves::Leaf &leaf : tree.leaves()) {
        if (!leaf.pd || leaf.parent < 0) // a leaf in no assembly stays a root
            continue;
        above.clear();
        for (int l = leaf.parent; l >= 0; l = tree.levels()[l].parent)
            above.push_back(l);
        for (auto l = above.rbegin(); l != above.rend(); ++l) {
            if (nodes[*l].pd)
                continue;
            // Link an assembly to its parent ONCE (on creation), not again for every leaf in it.
            const StepAssemblyLeaves::Level &level = tree.levels()[*l];
            nodes[*l] = write_node(level);
            if (level.parent >= 0)
                link(nodes[level.parent], nodes[*l].pd, nodes[*l].rep, level.name);
        }
        link(nodes[leaf.parent], leaf.pd, leaf.rep, leaf.name);
        flush();
    }
}

// "2 loop:empty, 1 surface:null": what `counts` has, in alphabetical order. `total` becomes their sum.
template <class Counts> std::string counted_kinds(const Counts &counts, long &total) {
    total = 0;
    std::string kinds;
    for (const auto &[kind, n] : std::map<std::string, long>(counts.begin(), counts.end())) {
        total += n;
        kinds += (kinds.empty() ? "" : ", ") + std::to_string(n) + " " + kind;
    }
    return kinds;
}

// Name on stderr what the written file lacks, for a caller that returns no dict: a line for drop_reasons and one for
// not_kept, each only if there is something in it. And one for edges_straightened and one for the loops that were
// turned or are unclear, whose faces are written. The numbers and names are those of the dicts.
inline void report_left_out(const adacpp::ifc_emit::FileStats &fs, const std::map<std::string, long> &not_kept = {}) {
    long n = 0;
    if (const std::string kinds = counted_kinds(fs.geom.drop_reasons, n); n)
        std::fprintf(stderr, "[BREP-DROPPED] geometry of the solids is missing in %ld places: %s\n", n, kinds.c_str());
    if (const std::string kinds = counted_kinds(not_kept, n); n)
        std::fprintf(stderr, "[BREP-NOT-KEPT] %ld records of the source have no counterpart: %s\n", n, kinds.c_str());
    fs.edges_straightened.report();
    report_turned_loops(fs.geom.loops());
}

// Say on stderr how many bodies are written as open surfaces, for a caller that returns no dict.
inline void report_surfaces(const adacpp::ifc_emit::FileStats &fs) {
    if (fs.surfaces_out)
        std::fprintf(stderr, "[BREP-SURFACES] %ld of %ld bodies have open shells, which are written as surfaces\n",
                     fs.surfaces_out, fs.bodies_out());
}

struct IfcToStepStats : adacpp::ifc_emit::FileStats, StepFormCounts {
    // What the source has and the file hasn't, by entity type. Geometry is not here but in drop_reasons.
    std::map<std::string, long> not_kept;

    // Name on stderr what not_brep counts, for a caller that returns no dict.
    void report_not_brep() const {
        long n = 0;
        if (const std::string kinds = counted_kinds(not_brep, n); n)
            std::fprintf(stderr,
                         "[STEP-NOT-BREP] %ld of %ld solids are written as their definition, not as faces: %s\n", n,
                         solids_out, kinds.c_str());
    }
};

// Native IFC->STEP (AP242): IfcResolver reads each product's analytic B-rep -> ng::, then the STEP
// emitter re-writes it (instances baked). Serial (per-product resolve is cheap; the shared
// IfcRepresentationMap brep is re-resolved per instance = baked). Round-trip with the STEP->IFC writer.
// An extrusion is written as its faces, which are exact, unless `native_solids` asks for its definition. Any other
// solid that isn't one of faces already keeps its definition. A curved outline is a polygon in all but the exact faces,
// and counted as such.
inline IfcToStepStats write_ifc_to_step_impl(const std::string &in_path, const std::string &out_path, double deflection,
                                             double angular_deg, long max_solids, bool native_solids = false) {
    using adacpp::ngeom::NgeomRoot;
    using adacpp::ngeom::Vec3;
    using adacpp::step_emit::StepBrepEmitter;
    IfcToStepStats fs;
    adacpp::prof::StepProfiler prof("stream_ifc_to_step");
    adacpp::tune_malloc_for_streaming();
    auto idx = adacpp::step::StreamIndex::from_file(in_path);
    prof.phase("scan_index");
    if (!idx.ok())
        return fs;
    adacpp::ifc_read::IfcResolver r(idx);
    fs.unit_scale = r.unit_scale();
    std::vector<long> roots = r.proxy_roots();
    if (max_solids > 0 && (long) roots.size() > max_solids)
        roots.resize(max_solids);
    fs.products_total = (long) roots.size();
    prof.phase("metadata");
    std::FILE *fp = std::fopen(out_path.c_str(), "wb");
    if (!fp)
        return fs;
    const adacpp::OutputFileGuard fp_guard(fp, out_path); // when an error leaves here
    std::string buf;
    buf.reserve(1 << 22);
    std::string hdr = step_header_block(fs.unit_scale);
    std::fwrite(hdr.data(), 1, hdr.size(), fp);
    long nid = step_header_last_id(fs.unit_scale, false); // continue after the shared header block
    auto flush = [&](bool force) {
        if (buf.size() >= (4u << 20) || force) {
            std::fwrite(buf.data(), 1, buf.size(), fp);
            buf.clear();
        }
    };
    StepAssemblyLeaves leaves; // per emitted solid
    StepColours colours;
    IfcSource source(idx);
    for (long pid : roots) {
        NgeomRoot root = r.resolve_product(pid);
        if (root.faces.empty() && !root.extrusion && !root.revolve && !root.boolean && !root.sweep && !root.sphere) {
            ++fs.products_skipped; // a product whose geometry the analytic reader couldn't represent
            continue;
        }
        ++fs.solids_in;
        fs.geom.note_loops(root.loops);
        prof.solid(root.faces.size());
        size_t ninst = root.transforms.empty() ? 1 : root.transforms.size();
        bool any = false, any_solid = false, any_surface = false, skipped = false;
        StepFormOfSolid form;
        const std::array<float, 4> rgba{root.cr, root.cg, root.cb, root.ca};
        StepForms forms;
        forms.native_solids = native_solids;
        forms.misfit = r.misfit();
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
            StepBrepEmitter em(nid, tfp, deflection, angular_deg);
            long rep_id = 0;
            std::vector<long> items;
            bool brep = true;
            long pd = emit_solid_step(em, buf, root, pid, &rep_id, &items, forms, &brep);
            if (pd) {
                if (root.has_color)
                    for (const long item : items)
                        colours.add(em, buf, rgba, item);
                nid = em.current_id();
                any = true;
                any_solid |= forms.solid;
                any_surface |= forms.surface;
                form.placed(brep, forms.why);
                leaves.add(pd, rep_id, k < root.instance_paths.size() ? &root.instance_paths[k] : nullptr);
            }
            if (pd || !skipped) { // a skipped solid's reason once, however many placements it has
                skipped = skipped || !pd;
                fs.geom.add(em.stats());
            }
        }
        fs.count_body(any_solid, any_surface);
        form.count(root, fs);
        if (any && root.has_color)
            if (const long n = source.other_colours(r, pid, rgba))
                fs.not_kept["IFCSTYLEDITEM"] += n;
        flush(false);
    }
    fs.solids_in -= fs.surfaces_only;
    fs.edges_straightened = r.straight_edges();
    r.report_dropped("the STEP file", fs.products_total);
    prof.phase("resolve+emit");
    // NAUO assembly tree over all emitted leaves (STEP counterpart of the IFC spatial tree).
    StepBrepEmitter emtree(nid, nullptr, deflection, angular_deg);
    emit_step_assembly_tree(emtree, buf, leaves, [&] { flush(false); });
    colours.finish(emtree, buf);
    const char *foot = "ENDSEC;\nEND-ISO-10303-21;\n";
    buf += foot;
    flush(true);
    std::fclose(fp);
    fp = nullptr;
    prof.phase("write_tail");
    return fs;
}

} // namespace adacpp::brep_convert
