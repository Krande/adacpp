// Native IFC advanced-B-rep reader -> ng:: neutral geometry, for the native IFC->STEP path. Parses an
// IFC4/IFC4X3 SPF file (same Part-21 grammar as STEP, so it reuses the STEP reader's StreamIndex +
// parse_statement) and resolves the geometry resource entities (IfcAdvancedBrep + analytic surfaces/
// curves + IfcMappedItem instancing) into ng::NgeomRoot — the inverse of ifc_emit.h. Dep-free
// (stdlib + ng:: + step_reader's Part-21). Scope: analytic B-rep IFC (the precise-geometry interop
// case + this codebase's own STEP->IFC output); tessellated/CSG IFC is out of scope (no faces -> the
// solid is skipped, counted, never silently mangled).
#pragma once

#include <cstdio>
#include <forward_list>
#include <limits>
#include <map>
#include <memory>
#include <set>
#include <string>
#include <unordered_map>
#include <unordered_set>
#include <vector>

#include "../cadit/step/operator_axes.h"
#include "../cadit/step/spf_text.h"
#include "../cadit/step/step_part21.h"
#include "../cadit/step/step_reader.h" // StreamIndex
#include "../geom/neutral/amount_limits.h"
#include "../geom/neutral/ngeom_bspline.h"
#include "../geom/neutral/ngeom_curves.h"
#include "../geom/neutral/ngeom_outline.h"
#include "../geom/neutral/ngeom_shell_sense.h"
#include "../geom/neutral/ngeom_surfaces.h"
#include "../geom/neutral/ngeom_topology.h"
#include "solid_transform.h"

namespace adacpp::ifc_read {

using namespace adacpp::ngeom;
using adacpp::step::Instance;
using adacpp::step::StreamIndex;
using adacpp::step::Value;

inline bool iequals(std::string_view a, const char *b) {
    size_t n = 0;
    for (; b[n]; ++n) {
        if (n >= a.size())
            return false;
        char ca = a[n], cb = b[n];
        if (ca >= 'a' && ca <= 'z')
            ca -= 32;
        if (cb >= 'a' && cb <= 'z')
            cb -= 32;
        if (ca != cb)
            return false;
    }
    return n == a.size();
}

// What one product's representation states and its NgeomRoot does not hold: items, faces, holes,
// openings, operands and curve segments the reader could not read. Keyed by what was lost, with the
// ids of the entities, so the losses of a product resolved in face slices merge to the same answer.
struct ProductLoss {
    std::map<std::string, std::set<long>> parts;
    bool body = false; // something other than a curve was lost
    size_t calls = 0;  // how often add() ran: tells whether a nested read already gave the reason

    bool empty() const {
        return parts.empty();
    }
    void clear() {
        parts.clear();
        body = false;
        calls = 0;
    }
    void add(long id, std::string what, bool is_body) {
        std::set<long> &ids = parts[std::move(what)];
        if (id > 0)
            ids.insert(id);
        body |= is_body;
        ++calls;
    }
    void merge(const ProductLoss &o) {
        for (const auto &[what, ids] : o.parts)
            parts[what].insert(ids.begin(), ids.end());
        body |= o.body;
        calls += o.calls;
    }
    // "<what> (#1, #2, #3 and 9 more); <what> (#7)"
    std::string text() const {
        constexpr size_t MAX_PARTS = 4, MAX_IDS = 3;
        std::string out;
        size_t n = 0;
        for (const auto &[what, ids] : parts) {
            if (n++ == MAX_PARTS)
                return out + "; and " + std::to_string(parts.size() - MAX_PARTS) + " more";
            out += (n > 1 ? "; " : "") + what;
            size_t k = 0;
            for (auto it = ids.begin(); it != ids.end() && k < MAX_IDS; ++it, ++k)
                out += (k ? ", #" : " (#") + std::to_string(*it);
            if (ids.size() > MAX_IDS)
                out += " and " + std::to_string(ids.size() - MAX_IDS) + " more";
            out += ids.empty() ? "" : ")";
        }
        return out;
    }
};

// A product that is not, or not wholly, in the output.
struct DroppedProduct {
    long id = 0;
    std::string guid, name, type, reason;
    static constexpr size_t MAX_NAMED = 20; // in one report on stderr
};
// "#12 IFCBEAM 'b1' (reason), #15 ..." for a report on stderr; `total` counts those not in `products`.
inline std::string dropped_text(const std::vector<DroppedProduct> &products, size_t total) {
    std::string out;
    for (size_t k = 0; k < products.size() && k < DroppedProduct::MAX_NAMED; ++k) {
        const DroppedProduct &p = products[k];
        out += (k ? ", #" : "#") + std::to_string(p.id) + " " + p.type + " '" + p.name + "'";
        if (!p.reason.empty())
            out += " (" + p.reason + ")";
    }
    return total > DroppedProduct::MAX_NAMED ? out + ", ..." : out;
}
// Name on stderr the `n` products that are written with another size than the one stated (IfcResolver::misfit).
inline void report_misfits(const std::vector<DroppedProduct> &products, size_t n, long total) {
    if (n)
        std::fprintf(stderr,
                     "[IFC-CHANGED] %zu of %ld products have a profile with a size that the others leave no room for, "
                     "and one that fits instead: %s\n",
                     n, total, dropped_text(products, n).c_str());
}

// One member of a structural model, as an IFC file states it -- NOT as geometry.
//
// WHY THIS IS NOT THE GEOMETRY PATH. A clash check, a quantity take-off and a tree walk all ask
// what a product IS (a beam of this section, running from here to there; a plate of this
// thickness), and none of them needs a triangle. Resolving that through the geometry reader means
// building the solid first and inferring the member back from it; resolving it here means reading
// the handful of entities that already say so -- the Axis representation's polyline, the swept
// area's profile, the extrusion depth -- which is one pass over the products and no tessellation
// at all. It is also the half a consumer WITHOUT a kernel can use: the same answer in the browser
// through the wasm build as on a worker.
//
// Lengths are in METRES: every value here is multiplied by the file's unit scale, so a consumer
// never has to ask which units the file was written in.
struct MemberInfo {
    int id = 0;                        //!< IFC entity id (#123), for addressing back into the file
    std::string guid;                  //!< IfcRoot.GlobalId
    std::string name;                  //!< IfcRoot.Name, may be empty
    std::string ifc_class;             //!< "IFCBEAM", "IFCPLATE", "IFCCOLUMN", ... as written
    std::string description;           //!< IfcRoot.Description, may be empty
    std::string object_type;           //!< IfcObject.ObjectType, may be empty
    std::string tag;                   //!< IfcElement.Tag, may be empty (or not an element)
    bool has_axis = false;             //!< whether p1/p2 carry a reference line
    std::array<double, 3> p1{0, 0, 0}; //!< axis start, WORLD coordinates, metres
    std::array<double, 3> p2{0, 0, 0}; //!< axis end
    std::string profile_name;          //!< the swept area's ProfileName ("IPE300"), may be empty
    std::string profile_type;          //!< "IFCISHAPEPROFILEDEF", "IFCARBITRARYPROFILEDEFWITHVOIDS", ...
    double depth = 0.0;                //!< extrusion depth: a plate's thickness, a beam's length, metres
    std::array<float, 16> placement{1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1}; //!< world matrix
    //! The swept area's OUTLINE in profile coordinates (metres), for every profile family the
    //! reader supports -- a catalogue I-section is synthesised from its parameters exactly as an
    //! arbitrary polyline is read from its points. This is what makes a PLATE reconstructable: a
    //! plate is its outline, a thickness and a plane, and none of that is expressible as a section
    //! name. Empty when the product carries no extruded area.
    std::vector<std::array<double, 2>> outline;
    bool has_position = false;                 //!< whether the three vectors below carry the swept plane
    std::array<double, 3> pos_origin{0, 0, 0}; //!< extrusion Position, in the product's LOCAL frame
    std::array<double, 3> pos_axis{0, 0, 1};   //!< its Z: the extrusion direction / plate normal
    std::array<double, 3> pos_ref{1, 0, 0};    //!< its X: where the outline's +x points
    //! The material the product is associated with, by name ("S355"), empty where the file
    //! states none. A member's MASS is its section times its length times this material's
    //! density, so a consumer computing quantities needs it as much as it needs the section.
    std::string material;
    //! What the file says about that material, verbatim: the IfcPropertySingleValue names with
    //! their numeric values ("MassDensity", "YoungModulus", "PoissonRatio", ...). Reported as the
    //! file NAMES them rather than mapped to some canonical set here -- the consumer already has
    //! names for these, and a reader that renamed them would be inventing a second vocabulary for
    //! the same facts.
    std::vector<std::pair<std::string, double>> material_props;
    //! The same, for properties whose value is text (a grade label, a standard reference). Kept
    //! rather than dropped because which NAME carries the grade varies by exporter -- this
    //! codebase writes "Grade", others write "StrengthGrade" -- and a reader that picked one
    //! would silently lose the other.
    std::vector<std::pair<std::string, std::string>> material_text_props;

    //! The world matrix again, in double precision. `placement` is float for the renderer's sake,
    //! which on a plant-sized model puts a member tens of micrometres off where the file has it --
    //! fine for a picture, not for a consumer rebuilding the member and comparing it to its
    //! neighbours. Column-major, like `placement`; file units are NOT applied to the translation
    //! here either (the consumer scales by the file's unit, as it does every other local length).
    std::array<double, 16> placement_d{1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1};
    //! The extrusion's direction, in the frame of its Position (normally +z).
    std::array<double, 3> extrude_dir{0, 0, 1};

    //! A profile boundary as the file states it, not as a polygon: an arc is reported as an arc.
    //! `outline` (above) is the sampled polygon a renderer wants; a consumer that reconstructs a
    //! SECTION needs to see that a corner is rounded and by how much, and a sampled arc says
    //! neither.
    struct ProfileCurve {
        std::string kind;                          //!< "polyline" | "indexed"; empty = not a supported curve
        std::vector<std::array<double, 3>> points; //!< metres, profile frame; z = 0 for a 2D list
        int dim = 2;                               //!< 2 or 3, as the point list was written
        //! IfcIndexedPolyCurve.Segments: (is_arc, 1-based point indices). Empty with
        //! `has_segments` false when the curve states none (its points are one polyline).
        std::vector<std::pair<bool, std::vector<int>>> segments;
        bool has_segments = false;
    };
    ProfileCurve outer_curve;
    std::vector<ProfileCurve> inner_curves;
    //! A parametric profile's length attributes by their IFC names ("OverallDepth", "Radius",
    //! "WallThickness", ...), in metres. Empty for an arbitrary (curve) profile.
    std::vector<std::pair<std::string, double>> profile_params;

    //! A property value as the file types it. Only the kinds a property set can carry as a
    //! single value or a list: a reader that mapped them onto one numeric type would turn a
    //! label that happens to be "12" into a number and a boolean into 1.0.
    struct PropValue {
        enum class Kind { None, Real, Int, Bool, Text, List } kind = Kind::None;
        double d = 0.0;
        long long i = 0;
        bool b = false;
        std::string s;
        std::vector<PropValue> items;
    };
    using PropSet = std::vector<std::pair<std::string, PropValue>>;
    //! The product's IfcPropertySets (IfcRelDefinesByProperties), by set name, holding their
    //! IfcPropertySingleValue / IfcPropertyListValue properties. Values are NOT unit-scaled: a
    //! property's unit is the property's business, not the geometry's.
    std::vector<std::pair<std::string, PropSet>> psets;
    //! The IfcProfileProperties sets attached to the swept profile, by set name (raw values).
    std::vector<std::pair<std::string, PropSet>> profile_properties;

    //! One planar half-space clipped off the swept body: the body is
    //! IfcBooleanClippingResult(.DIFFERENCE., <body so far>, IfcHalfSpaceSolid(IfcPlane, flag)),
    //! once per cut. Innermost first, i.e. in the order the cuts were applied. Plane in the
    //! product's LOCAL frame (the frame the body is in), origin in metres.
    struct HalfSpaceCut {
        std::array<double, 3> origin{0, 0, 0};
        std::array<double, 3> normal{0, 0, 1};
        std::array<double, 3> xdir{1, 0, 0};
        bool agreement = true; //!< IfcHalfSpaceSolid.AgreementFlag
    };
    std::vector<HalfSpaceCut> cuts;
};

class IfcResolver {
public:
    explicit IfcResolver(const StreamIndex &idx) : idx_(idx) {}

    // Root products: scan for IfcBuildingElementProxy (or any product carrying an AdvancedBrep). Each
    // yields one NgeomRoot (geometry + per-instance world transforms from IfcMappedItem).
    std::vector<long> proxy_roots() {
        // A geometric product is any IfcProduct whose Representation (arg 6 in every IfcProduct
        // subtype) refs an IfcProductDefinitionShape. Resolving by representation — instead of the
        // old cheap name allowlist, which missed subtypes like IfcSanitaryTerminal / MEP / furniture
        // terminals — catches every product the ifcopenshell reader would, with no schema.
        build_rel_maps(); // populate openings_ so opening elements are excluded (they cut their host)
        if (idx_.has_types())
            return proxy_roots_typed();
        std::unordered_set<long> pds; // IfcProductDefinitionShape ids
        std::string scratch;
        for (long id : idx_.ids)
            if (iequals(type_of(id, scratch), "IFCPRODUCTDEFINITIONSHAPE"))
                pds.insert(id);
        std::vector<long> roots;
        std::string stmt_scratch;
        Instance probe;
        for (long id : idx_.ids) {
            if (openings_.count(id))
                continue; // an IfcOpeningElement — subtracted from its host, not a standalone product
            std::string_view t = type_of(id, scratch);
            if (is_product_type(t)) { // fast path for the common structural types (no full parse)
                roots.push_back(id);
                continue;
            }
            if (t.empty() || is_never_product_type(t))
                continue; // complex instance, or a geometry/topology entity: not an IfcProduct
            // Parse into a scratch Instance, NOT inst(): the cache would keep every statement this scan
            // touches -- on a 1 GB IFC that held ~9 GB of parsed geometry after the loop, freed only
            // product by product during the stream.
            std::string_view stmt = idx_.statement_bytes(id, stmt_scratch);
            if (stmt.empty())
                continue;
            probe = Instance{}; // views into stmt_scratch (or the in-memory source), used right here
            if (adacpp::step::parse_statement(stmt, probe) && probe.args.size() > 6 && probe.args[6].is_ref() &&
                pds.count(probe.args[6].i))
                roots.push_back(id);
        }
        return roots;
    }

    // proxy_roots over the scan's type table: one verdict per entity TYPE instead of per statement, and
    // a type whose first parsed instance has no Representation slot (<= 6 attributes; every instance of
    // a type has the same attribute count) is never parsed again. Same products, same order.
    std::vector<long> proxy_roots_typed() {
        const auto &names = idx_.type_names;
        const auto &types = idx_.types;
        enum : uint8_t { UNKNOWN, PRODUCT, NEVER, PROBE };
        std::vector<uint8_t> verdict(names.size(), UNKNOWN);
        uint16_t pds_code = 0;
        for (size_t c = 1; c < names.size(); ++c)
            if (iequals(names[c], "IFCPRODUCTDEFINITIONSHAPE"))
                pds_code = (uint16_t) c;
        std::unordered_set<long> pds; // IfcProductDefinitionShape ids
        if (pds_code)
            for (size_t i = 0; i < types.size(); ++i)
                if (types[i] == pds_code)
                    pds.insert(idx_.ids[i]);
        std::vector<long> roots;
        std::string stmt_scratch;
        Instance probe;
        for (size_t i = 0; i < types.size(); ++i) {
            const long id = idx_.ids[i];
            uint8_t &v = verdict[types[i]];
            if (v == UNKNOWN) {
                const std::string &t = names[types[i]];
                v = t.empty() || is_never_product_type(t) ? NEVER : is_product_type(t) ? PRODUCT : PROBE;
            }
            if (v == NEVER || openings_.count(id))
                continue;
            if (v == PRODUCT) {
                roots.push_back(id);
                continue;
            }
            std::string_view stmt = idx_.statement_bytes(id, stmt_scratch);
            probe = Instance{}; // views into stmt_scratch (or the in-memory source), used right here
            if (stmt.empty() || !adacpp::step::parse_statement(stmt, probe))
                continue;
            if (probe.args.size() <= 6) {
                v = NEVER;
                continue;
            }
            if (probe.args[6].is_ref() && pds.count(probe.args[6].i))
                roots.push_back(id);
        }
        return roots;
    }

    // Entity types that are never an IfcProduct and make up the bulk of a large file (points, loops,
    // faces, directions, placements...): the product scan skips them without parsing.
    static bool is_never_product_type(std::string_view t) {
        static const char *kinds[] = {"IFCCARTESIANPOINT",
                                      "IFCPOLYLOOP",
                                      "IFCFACEOUTERBOUND",
                                      "IFCFACEBOUND",
                                      "IFCFACE",
                                      "IFCDIRECTION",
                                      "IFCAXIS2PLACEMENT3D",
                                      "IFCAXIS2PLACEMENT2D",
                                      "IFCLOCALPLACEMENT",
                                      "IFCCARTESIANPOINTLIST3D",
                                      "IFCCARTESIANPOINTLIST2D",
                                      "IFCTRIANGULATEDFACESET",
                                      "IFCPOLYGONALFACESET",
                                      "IFCINDEXEDPOLYGONALFACE",
                                      "IFCADVANCEDFACE",
                                      "IFCORIENTEDEDGE",
                                      "IFCEDGECURVE",
                                      "IFCEDGELOOP",
                                      "IFCVERTEXPOINT",
                                      "IFCLINE",
                                      "IFCVECTOR",
                                      "IFCPOLYLINE",
                                      "IFCCIRCLE",
                                      "IFCPLANE",
                                      "IFCBSPLINESURFACEWITHKNOTS",
                                      "IFCBSPLINECURVEWITHKNOTS",
                                      "IFCCLOSEDSHELL",
                                      "IFCOPENSHELL",
                                      "IFCFACETEDBREP",
                                      "IFCADVANCEDBREP",
                                      "IFCSTYLEDITEM",
                                      "IFCPRESENTATIONSTYLEASSIGNMENT",
                                      "IFCSURFACESTYLE",
                                      "IFCSHAPEREPRESENTATION",
                                      "IFCPRODUCTDEFINITIONSHAPE",
                                      "IFCPROPERTYSINGLEVALUE",
                                      "IFCRELDEFINESBYPROPERTIES",
                                      "IFCPROPERTYSET",
                                      "IFCMAPPEDITEM",
                                      "IFCCARTESIANTRANSFORMATIONOPERATOR3D",
                                      "IFCREPRESENTATIONMAP"};
        for (const char *k : kinds)
            if (iequals(t, k))
                return true;
        return false;
    }

    // The geometry-bearing IfcElement subtypes (cheap type-name test — avoids parsing every entity on
    // a giant file). Anything not listed (or with unrepresentable geometry) is skipped -> OCC fallback.
    static bool is_product_type(std::string_view t) {
        static const char *kinds[] = {
            "IFCBUILDINGELEMENTPROXY", "IFCMECHANICALFASTENER", "IFCELEMENTASSEMBLY", "IFCFASTENER",
            "IFCDISCRETEACCESSORY", "IFCBUILDINGELEMENTPART", "IFCBEAM", "IFCCOLUMN", "IFCMEMBER", "IFCPLATE",
            "IFCWALL", "IFCWALLSTANDARDCASE", "IFCSLAB", "IFCFOOTING", "IFCPILE", "IFCROOF", "IFCSTAIR",
            "IFCSTAIRFLIGHT", "IFCRAMP", "IFCRAMPFLIGHT", "IFCRAILING", "IFCCOVERING", "IFCCURTAINWALL", "IFCDOOR",
            "IFCWINDOW", "IFCCHIMNEY", "IFCSHADINGDEVICE", "IFCPIPESEGMENT", "IFCPIPEFITTING", "IFCDUCTSEGMENT",
            "IFCDUCTFITTING", "IFCFLOWSEGMENT", "IFCFLOWFITTING", "IFCFLOWTERMINAL", "IFCFLOWCONTROLLER",
            "IFCDISTRIBUTIONELEMENT", "IFCENERGYCONVERSIONDEVICE", "IFCREINFORCINGBAR", "IFCREINFORCINGMESH",
            "IFCTENDON", "IFCTENDONANCHOR", "IFCFURNISHINGELEMENT", "IFCFURNITURE", "IFCSYSTEMFURNITUREELEMENT",
            "IFCCIVILELEMENT", "IFCGEOGRAPHICELEMENT",
            // *StandardCase / *ElementedCase product subtypes (NB: the *TYPE entities are NOT products)
            "IFCBEAMSTANDARDCASE", "IFCCOLUMNSTANDARDCASE", "IFCMEMBERSTANDARDCASE", "IFCPLATESTANDARDCASE",
            "IFCSLABSTANDARDCASE", "IFCSLABELEMENTEDCASE", "IFCWALLELEMENTEDCASE", "IFCDOORSTANDARDCASE",
            "IFCWINDOWSTANDARDCASE"};
        for (const char *k : kinds)
            if (iequals(t, k))
                return true;
        return false;
    }

    // The same answer, computed once. `unit_scale()` scans the whole index, which is fine to ask a
    // file once and wrong to ask per product -- `product_member` needs it for every member it
    // reports.
    double unit_scale_cached() {
        if (us_cache_ < 0)
            us_cache_ = unit_scale();
        return us_cache_;
    }

    // Metres per unit of one IfcSIUnit(Dimensions, UnitType, Prefix, Name) that is a LENGTHUNIT in
    // METRE, or -1 when `in` is not one.
    static double si_length_scale(const Instance &in) {
        if (in.args.size() < 4)
            return -1.0;
        bool is_len = in.args[1].kind == adacpp::step::Kind::Enum && in.args[1].s == "LENGTHUNIT";
        bool is_metre = in.args[3].kind == adacpp::step::Kind::Enum && in.args[3].s == "METRE";
        if (!is_len || !is_metre)
            return -1.0;
        if (in.args[2].kind != adacpp::step::Kind::Enum)
            return 1.0; // no prefix -> METRE
        std::string_view pf = in.args[2].s;
        if (pf == "MILLI")
            return 1e-3;
        if (pf == "CENTI")
            return 1e-2;
        if (pf == "DECI")
            return 1e-1;
        if (pf == "KILO")
            return 1e3;
        if (pf == "MICRO")
            return 1e-6;
        return 1.0;
    }

    // Metres per unit of the length unit `id` names: an IfcSIUnit, or an IfcConversionBasedUnit
    // (an inch, a foot) whose ConversionFactor -- IfcMeasureWithUnit(ValueComponent, UnitComponent)
    // -- is that many of another length unit. -1 when `id` is no length unit.
    double length_unit_scale(long id, int depth = 0) {
        if (depth > 4)
            return -1.0;
        std::string scratch;
        std::string_view t = type_of(id, scratch);
        const Instance *in = inst(id);
        if (!in)
            return -1.0;
        if (iequals(t, "IFCSIUNIT"))
            return si_length_scale(*in);
        if (!iequals(t, "IFCCONVERSIONBASEDUNIT") || in->args.size() < 4 ||
            !(in->args[1].kind == adacpp::step::Kind::Enum && in->args[1].s == "LENGTHUNIT"))
            return -1.0;
        const Instance *mwu = inst(ref_arg(*in, 3));
        if (!mwu)
            return -1.0;
        // IfcMeasureWithUnit(ValueComponent, UnitComponent). The value is a typed parameter --
        // IfcLengthMeasure(x) parses to a keyword and a one-number list, as in plane_angle_scale --
        // so take the first number for the value and the last reference for the unit.
        double value = -1.0;
        long unit = 0;
        for (const Value &a : mwu->args) {
            if (value < 0 && numeric(a))
                value = a.as_double();
            else if (value < 0 && a.is_list() && !a.items.empty() && numeric(a.items[0]))
                value = a.items[0].as_double();
            else if (a.is_ref())
                unit = a.i;
        }
        if (!(value > 0) || unit <= 0)
            return -1.0;
        double base = length_unit_scale(unit, depth + 1);
        return base > 0 ? value * base : -1.0;
    }

    // The file's length unit as metres-per-unit. The unit the project assigns
    // (IfcUnitAssignment) wins: a file may state more than one length unit, and the first IfcSIUnit
    // in it need not be the one in use. Without an assignment naming one, the first
    // IfcSIUnit(*,.LENGTHUNIT.,prefix,.METRE.) is taken, as before.
    double unit_scale() {
        std::string scratch;
        for (long id : idx_.ids) {
            if (!iequals(type_of(id, scratch), "IFCUNITASSIGNMENT"))
                continue;
            const Instance *ua = inst(id); // (Units)
            if (!ua || ua->args.empty() || !ua->args[0].is_list())
                continue;
            std::vector<long> units; // copied: resolving a unit parses more statements
            for (const Value &u : ua->args[0].items)
                if (u.is_ref())
                    units.push_back(u.i);
            for (long u : units) {
                double s = length_unit_scale(u);
                if (s > 0)
                    return s;
            }
        }
        for (long id : idx_.ids) {
            if (!iequals(type_of(id, scratch), "IFCSIUNIT"))
                continue;
            const Instance *in = inst(id); // (Dimensions, UnitType, Prefix, Name)
            if (!in)
                continue;
            double s = si_length_scale(*in);
            if (s > 0)
                return s;
        }
        return 1.0;
    }

    // Radians per model plane-angle unit. IfcSIUnit RADIAN => 1; an IfcConversionBasedUnit for
    // PLANEANGLEUNIT (DEGREE/GRAD) carries the exact ratio in its ConversionFactor
    // (IfcMeasureWithUnit.ValueComponent) -> use it so trimmed-circle parameters expressed in
    // degrees (curve-parameters-in-degrees.ifc) sample the same arc as the radian model.
    double plane_angle_scale() {
        if (angle_scale_ > 0)
            return angle_scale_;
        angle_scale_ = 1.0; // default: radian
        std::string scratch;
        for (long id : idx_.ids) {
            std::string_view t = type_of(id, scratch);
            if (!iequals(t, "IFCCONVERSIONBASEDUNIT"))
                continue;
            const Instance *in = inst(id); // (Dimensions, UnitType, Name, ConversionFactor)
            if (!in || in->args.size() < 4 ||
                !(in->args[1].kind == adacpp::step::Kind::Enum && in->args[1].s == "PLANEANGLEUNIT"))
                continue;
            const Instance *mwu = inst(ref_arg(*in, 3)); // IfcMeasureWithUnit(ValueComponent, UnitComponent)
            if (mwu) // ValueComponent = IfcPlaneAngleMeasure(x): [Keyword, List[Real]]
                for (const Value &a : mwu->args) {
                    if (numeric(a)) {
                        angle_scale_ = a.as_double();
                        break;
                    }
                    if (a.is_list() && !a.items.empty() && numeric(a.items[0])) {
                        angle_scale_ = a.items[0].as_double();
                        break;
                    }
                }
            break;
        }
        return angle_scale_;
    }

    // Presentation colour. IfcStyledItem(Item, Styles, Name): Item=arg0 is the geometry rep item id
    // (the same id resolve_item consumes), Styles=arg1. Build a one-time map rep-item-id -> rgba by
    // resolving each styled item's style tree to its IfcColourRgb (+ transparency). Persistent across
    // products (clear_cache() must not wipe it). Mirrors the STEP reader's colour_map_/find_colour.
    void build_colour_map() {
        if (colour_map_built_)
            return;
        colour_map_built_ = true;
        std::string scratch;
        for (long id : idx_.ids) {
            if (!iequals(type_of(id, scratch), "IFCSTYLEDITEM"))
                continue;
            const Instance *si = inst(id);
            if (!si || si->args.empty() || !si->args[0].is_ref())
                continue;
            std::array<float, 4> rgba{0.5f, 0.5f, 0.5f, 1.0f};
            if (resolve_styles_color(si->args.size() > 1 ? si->args[1] : Value{}, rgba))
                colour_map_[si->args[0].i] = rgba;
        }
    }
    // BFS over a Styles ref-tree to the first IfcColourRgb (r/g/b = args[1..3]) + alpha from the
    // IfcSurfaceStyleShading/Rendering transparency (arg1). Walks IfcSurfaceStyle (styles=arg2),
    // IfcPresentationStyleAssignment (2x3 wrapper), etc. by collecting every ref arg — so it handles
    // IFC2x3 and IFC4/4x3 without schema-specific level walking.
    bool resolve_styles_color(const Value &styles, std::array<float, 4> &rgba) {
        std::vector<long> stack;
        auto push_refs = [&](const Value &v) {
            if (v.is_ref())
                stack.push_back(v.i);
            else if (v.is_list())
                for (const Value &e : v.items)
                    if (e.is_ref())
                        stack.push_back(e.i);
        };
        push_refs(styles);
        std::unordered_set<long> seen;
        bool found = false;
        int guard = 0;
        while (!stack.empty() && guard++ < 500) {
            long id = stack.back();
            stack.pop_back();
            if (!seen.insert(id).second)
                continue;
            const Instance *in = inst(id);
            if (!in)
                continue;
            std::string_view t = in->type;
            if (iequals(t, "IFCCOLOURRGB")) {
                rgba[0] = (float) ad(in, 1);
                rgba[1] = (float) ad(in, 2);
                rgba[2] = (float) ad(in, 3);
                found = true;
                continue;
            }
            if (iequals(t, "IFCSURFACESTYLESHADING") || iequals(t, "IFCSURFACESTYLERENDERING")) {
                if (in->args.size() > 1 && numeric(in->args[1]))
                    rgba[3] = 1.0f - (float) in->args[1].as_double(); // Transparency -> alpha
                if (!in->args.empty() && in->args[0].is_ref())
                    stack.push_back(in->args[0].i); // SurfaceColour
                continue;
            }
            for (const Value &a : in->args)
                push_refs(a); // IfcSurfaceStyle / PresentationStyleAssignment / StyledRepresentation ...
        }
        return found;
    }
    // Look up a rep item's colour, unwrapping an IfcMappedItem to its mapped representation's items
    // (the style may sit on the shared inner geometry).
    bool find_item_colour(long iid, std::array<float, 4> &rgba, int depth = 0) {
        auto it = colour_map_.find(iid);
        if (it != colour_map_.end()) {
            rgba = it->second;
            return true;
        }
        if (depth > 4)
            return false;
        const Instance *in = inst(iid);
        const adacpp::step::RecordPath::Step on(path_, iid);
        if (!in || !on)
            return false;
        if (iequals(in->type, "IFCMAPPEDITEM")) {
            const Instance *rm = inst(ref_arg(*in, 0)); // IfcRepresentationMap
            if (rm && rm->args.size() > 1) {
                const Instance *sr = inst(ref_arg(*rm, 1)); // MappedRepresentation
                if (sr && sr->args.size() > 3 && sr->args[3].is_list())
                    for (const Value &m : sr->args[3].items)
                        if (m.is_ref() && find_item_colour(m.i, rgba, depth + 1))
                            return true;
            }
        } else if (iequals(in->type, "IFCBOOLEANCLIPPINGRESULT") || iequals(in->type, "IFCBOOLEANRESULT")) {
            // (Operator, FirstOperand, SecondOperand) — the style usually rides the base operand.
            for (int ai : {1, 2}) {
                long op = ref_arg(*in, (size_t) ai);
                if (op > 0 && find_item_colour(op, rgba, depth + 1))
                    return true;
            }
        }
        return false;
    }

    // Spatial hierarchy. IfcRelContainedInSpatialStructure(.., RelatedElements=arg4 list,
    // RelatingStructure=arg5) puts products in a storey/space; IfcRelAggregates(.., RelatingObject=arg4,
    // RelatedObjects=arg5 list) nests storey->building->site->project (and sub-assemblies). Build both
    // reverse maps once (persistent; clear_cache must not wipe them) so a product can walk up to root.
    // product -> IfcMaterial, and IfcMaterial -> its property sets. Built once, like the spatial
    // relations above and for the same reason: both are INVERSE attributes, which a Part-21 file
    // does not carry, so the only way to answer "what material is this product" is to have walked
    // the IfcRelAssociatesMaterial and IfcMaterialProperties statements first.
    void build_material_maps() {
        if (mat_maps_built_)
            return;
        mat_maps_built_ = true;
        std::string scratch;
        for (long id : idx_.ids) {
            std::string_view t = type_of(id, scratch);
            if (iequals(t, "IFCRELASSOCIATESMATERIAL")) {
                // (GlobalId, OwnerHistory, Name, Description, RelatedObjects, RelatingMaterial)
                const Instance *in = inst(id);
                if (!in || in->args.size() < 6)
                    continue;
                long mat = ref_arg(*in, 5);
                if (mat > 0 && in->args[4].is_list())
                    for (const Value &e : in->args[4].items)
                        if (e.is_ref())
                            material_of_[e.i] = mat;
            } else if (iequals(t, "IFCMATERIALPROPERTIES") || iequals(t, "IFCEXTENDEDPROPERTIES")) {
                // IFC4 IfcMaterialProperties(Name, Description, Properties, Material) -- arg 3 is
                // the material the set belongs to.
                const Instance *in = inst(id);
                if (!in || in->args.size() < 4)
                    continue;
                long mat = ref_arg(*in, 3);
                if (mat > 0)
                    mat_props_[mat].push_back(id);
            } else if (iequals(t, "IFCPROFILEPROPERTIES")) {
                // IfcProfileProperties(Name, Description, Properties, ProfileDefinition)
                const Instance *in = inst(id);
                if (!in || in->args.size() < 4)
                    continue;
                long prof = ref_arg(*in, 3);
                if (prof > 0)
                    profile_props_[prof].push_back(id);
            } else if (iequals(t, "IFCRELDEFINESBYPROPERTIES")) {
                // (GlobalId, OwnerHistory, Name, Description, RelatedObjects, RelatingPropertyDefinition);
                // the definition is one set, or (IFC4) a set of them.
                const Instance *in = inst(id);
                if (!in || in->args.size() < 6 || !in->args[4].is_list())
                    continue;
                std::vector<long> sets;
                if (in->args[5].is_ref())
                    sets.push_back(in->args[5].i);
                else if (in->args[5].is_list())
                    for (const Value &e : in->args[5].items)
                        if (e.is_ref())
                            sets.push_back(e.i);
                for (const Value &e : in->args[4].items)
                    if (e.is_ref())
                        for (long s : sets)
                            psets_of_[e.i].push_back(s);
            }
        }
    }

    // An IfcRelAssociatesMaterial may relate a product to a bare IfcMaterial or to one of the
    // SET forms (profile set, layer set and its usage, constituent set, list). A member carries
    // one material in every case this reader reports, so the sets resolve to their first entry --
    // and a layered plate whose layers differ is a case to answer honestly later rather than to
    // average into a number nobody can trace.
    long resolve_material(long id, int depth = 0) {
        const Instance *in = inst(id);
        if (!in || depth > 8)
            return 0;
        if (iequals(in->type, "IFCMATERIAL"))
            return id;
        auto first_ref = [&](int arg) -> long {
            if (in->args.size() > (size_t) arg && in->args[arg].is_list())
                for (const Value &e : in->args[arg].items)
                    if (e.is_ref())
                        return e.i;
            return 0;
        };
        if (iequals(in->type, "IFCMATERIALPROFILESETUSAGE") || iequals(in->type, "IFCMATERIALLAYERSETUSAGE"))
            return resolve_material(ref_arg(*in, 0), depth + 1); // ForProfileSet / ForLayerSet
        if (iequals(in->type, "IFCMATERIALPROFILESET"))
            return resolve_material(first_ref(2), depth + 1); // MaterialProfiles
        if (iequals(in->type, "IFCMATERIALPROFILE") || iequals(in->type, "IFCMATERIALLAYER"))
            return resolve_material(ref_arg(*in, iequals(in->type, "IFCMATERIALPROFILE") ? 2 : 0), depth + 1);
        if (iequals(in->type, "IFCMATERIALLAYERSET"))
            return resolve_material(first_ref(0), depth + 1); // MaterialLayers
        if (iequals(in->type, "IFCMATERIALCONSTITUENTSET"))
            return resolve_material(first_ref(2), depth + 1); // MaterialConstituents
        if (iequals(in->type, "IFCMATERIALCONSTITUENT"))
            return resolve_material(ref_arg(*in, 2), depth + 1);
        if (iequals(in->type, "IFCMATERIALLIST"))
            return resolve_material(first_ref(0), depth + 1); // Materials
        return 0;
    }

    // Name + stated properties of the product's material. Empty name where the file associates
    // none, which is a fact about the file and not an error.
    void fill_material(long pid, MemberInfo &m) {
        build_material_maps();
        auto it = material_of_.find(pid);
        if (it == material_of_.end())
            return;
        long mat = resolve_material(it->second);
        const Instance *mi = inst(mat);
        if (!mi)
            return;
        if (!mi->args.empty() && mi->args[0].kind == adacpp::step::Kind::Str)
            m.material = spf::read_text(mi->args[0].s);
        auto props = mat_props_.find(mat);
        if (props == mat_props_.end())
            return;
        for (long set_id : props->second) {
            const Instance *ps = inst(set_id);
            if (!ps || ps->args.size() < 3 || !ps->args[2].is_list())
                continue;
            for (const Value &pref : ps->args[2].items) {
                if (!pref.is_ref())
                    continue;
                const Instance *pv = inst(pref.i);
                // IfcPropertySingleValue(Name, Description, NominalValue, Unit)
                if (!pv || !iequals(pv->type, "IFCPROPERTYSINGLEVALUE") || pv->args.size() < 3)
                    continue;
                if (pv->args[0].kind != adacpp::step::Kind::Str)
                    continue;
                std::string name = spf::read_text(pv->args[0].s);
                // A TYPED value -- IFCPRESSUREMEASURE(355000000.) -- is not one argument but two
                // adjacent ones, a keyword and a list (see step_part21.h's own note). Reading
                // NominalValue as args[2] therefore hands back the type NAME and never a value,
                // which is how this came out empty on a file that states seven properties per
                // material.
                const Value *nv = &pv->args[2];
                if (nv->kind == adacpp::step::Kind::Keyword && pv->args.size() > 3 && pv->args[3].is_list() &&
                    !pv->args[3].items.empty())
                    nv = &pv->args[3].items[0];
                if (nv->kind == adacpp::step::Kind::Str)
                    m.material_text_props.emplace_back(std::move(name), spf::read_text(nv->s));
                else if (numeric(*nv))
                    m.material_props.emplace_back(std::move(name), nv->as_double());
            }
        }
    }

    void build_rel_maps() {
        if (rel_maps_built_)
            return;
        rel_maps_built_ = true;
        std::string scratch;
        for (long id : idx_.ids) {
            std::string_view t = type_of(id, scratch);
            if (iequals(t, "IFCRELCONTAINEDINSPATIALSTRUCTURE")) {
                const Instance *in = inst(id);
                if (!in || in->args.size() < 6)
                    continue;
                long structure = ref_arg(*in, 5);
                if (in->args[4].is_list())
                    for (const Value &e : in->args[4].items)
                        if (e.is_ref())
                            contained_of_[e.i] = structure;
            } else if (iequals(t, "IFCRELAGGREGATES")) {
                const Instance *in = inst(id);
                if (!in || in->args.size() < 6)
                    continue;
                long parent = ref_arg(*in, 4);
                if (in->args[5].is_list())
                    for (const Value &e : in->args[5].items)
                        if (e.is_ref())
                            parent_of_[e.i] = parent;
            } else if (iequals(t, "IFCRELVOIDSELEMENT")) {
                // (…, RelatingBuildingElement=arg 4, RelatedOpeningElement=arg 5): the opening is
                // subtracted from the host element's solid (a hole/recess) and never rendered on its own.
                const Instance *in = inst(id);
                if (!in || in->args.size() < 6)
                    continue;
                long host = ref_arg(*in, 4), opening = ref_arg(*in, 5);
                if (host > 0 && opening > 0) {
                    voids_[host].push_back(opening);
                    openings_.insert(opening);
                }
            }
        }
    }
    // Root-first (id, name) levels from IfcProject down to the product — the assembly path the adapy
    // consumer turns into the scene tree. One path (IFC products are single-instance here).
    std::vector<std::pair<int, std::string>> product_path(long pid, const Instance &p) {
        build_rel_maps();
        auto next_up = [&](long id) -> long {
            auto a = parent_of_.find(id);
            if (a != parent_of_.end())
                return a->second;
            auto c = contained_of_.find(id);
            return c != contained_of_.end() ? c->second : 0;
        };
        std::vector<std::pair<int, std::string>> path;
        path.push_back({(int) pid, name_or_guid(p)}); // deepest level = the product itself
        std::unordered_set<long> seen{pid};
        long up = next_up(pid);
        int guard = 0;
        while (up > 0 && seen.insert(up).second && guard++ < 64) {
            const Instance *s = inst(up);
            path.push_back({(int) up, s ? name_or_guid(*s) : std::string()});
            up = next_up(up);
        }
        std::reverse(path.begin(), path.end()); // root-first
        return path;
    }

    // Build the NgeomRoot for a product id (faces + name + per-instance transforms). A product that can't
    // be read WHOLE comes back without geometry: the caller counts it as skipped, and may convert it
    // another way without getting any part of it twice. report_dropped() names those products.
    NgeomRoot resolve_product(long pid) {
        NgeomRoot root = resolve_product_partial(pid);
        const bool drawable = !root.faces.empty() || root.extrusion || root.revolve || root.sweep || root.boolean ||
                              !root.polylines.empty();
        if (!drawable && !root.recognized_empty && loss_.empty())
            lose(0, "no solid, surface or curve among its items");
        if (!loss_.empty()) {
            root.faces.clear();
            root.shells.clear();
            root.extrusion = nullptr;
            root.revolve = nullptr;
            root.sweep = nullptr;
            root.boolean = nullptr;
            root.polylines.clear();
            root.loops = {};
            if (n_dropped_++ < DroppedProduct::MAX_NAMED) // the rest are only counted
                dropped_.push_back({pid, product_guid(pid), product_name(pid), product_type(pid), loss_.text()});
        } else if (misfit_ && n_misfits_++ < DroppedProduct::MAX_NAMED) {
            misfits_.push_back({pid, product_guid(pid), product_name(pid), product_type(pid), misfit_});
        }
        return root;
    }
    // Name on stderr the products resolve_product() withheld since the last call, out of `total`, and those it changed.
    void report_dropped(const char *output, long total) {
        if (n_dropped_)
            std::fprintf(stderr, "[IFC-DROPPED] %zu of %ld products can't be read whole and are NOT in %s: %s\n",
                         n_dropped_, total, output, dropped_text(dropped_, n_dropped_).c_str());
        dropped_.clear();
        n_dropped_ = 0;
        report_misfits(misfits_, n_misfits_, total);
        misfits_.clear();
        n_misfits_ = 0;
    }
    // What the last resolve_product_partial() left out (of the face window's faces, where one is set).
    const ProductLoss &loss() const {
        return loss_;
    }

    // Why the solid of the last resolved product isn't quite the one its profile states: a radius or a slope that the
    // profile's other sizes leave no room for. Null if it is.
    const char *misfit() const {
        return misfit_;
    }

    // resolve_product, but keeping what could be read of an incomplete product, for a caller with no
    // other way to convert it. That caller must report loss().
    NgeomRoot resolve_product_partial(long pid) {
        NgeomRoot root;
        loss_.clear();
        misfit_ = nullptr;
        path_ = {};
        face_seen_ = 0;
        shell_seen_ = 0;
        loops_ = {};
        solid_src_ = 0;
        mixed_ = false;
        boolean_ = false;
        uses_.clear();
        face_items_.clear();
        placed_faces_ = 0;
        mapped_path_.clear();
        nested_mapped_ = 0;
        mapped_over_ = false;
        corners_.clear(face_windowed() && face_hi_ != 0 && !face_records_);
        corners_over_ = false;
        body_over_ = false;
        in_openings_ = false;
        lost_items_.clear();
        copied_ = 0;
        const Instance *p = inst(pid);
        if (!p)
            return root;
        root.id = name_or_guid(*p);
        // IfcBuildingElementProxy.Representation (arg 6) -> IfcProductDefinitionShape.Representations
        // (arg 2) -> IfcShapeRepresentation.Items (arg 3).
        long rep = ref_arg(*p, 6);
        const Instance *pds = inst(rep);
        if (!pds || pds->args.size() < 3) {
            // No (resolvable) Representation -> an intentionally geometry-less container/spatial product
            // (e.g. an IfcElementAssembly aggregating rebars, reached via the is_product_type fast path).
            // Recognized, not an unsupported skip -> the stream won't waste an OCC fallback on it.
            root.recognized_empty = true;
            return root;
        }
        // IfcShapeRepresentation: (ContextOfItems, RepresentationIdentifier, RepresentationType, Items).
        // A product may carry several reps: "Body"/"Facetation"/"Tessellation" are the 3D shape;
        // "Axis" is a reference curve (render only when there is NO body — an alignment segment IS
        // its axis); "FootPrint"/"Annotation"/"Profile"/"Plan"/"Box" are 2D and never rendered in
        // 3D. Pick the right class so a beam's Axis polyline doesn't collide with its Body extrusion,
        // and an alignment takes its 3D gradient Axis rather than its 2D FootPrint.
        auto rep_id = [](const Instance *sr) -> std::string_view {
            if (sr->args.size() > 1 && sr->args[1].kind == adacpp::step::Kind::Str)
                return sr->args[1].s;
            return {};
        };
        auto is_2d_only = [](std::string_view id) {
            return id == "FootPrint" || id == "Annotation" || id == "Profile" || id == "Plan" || id == "Box";
        };
        auto is_axis = [](std::string_view id) { return id == "Axis"; };
        bool has_body = false;
        for (const Value &srref : pds->args[2].items) {
            const Instance *sr = inst(srref.i);
            if (sr && sr->args.size() >= 4) {
                std::string_view id = rep_id(sr);
                if (!is_2d_only(id) && !is_axis(id)) {
                    has_body = true;
                    break;
                }
            }
        }
        std::vector<long> item_ids; // the rep-item ids (IfcStyledItem keys colour on these)
        for (const Value &srref : pds->args[2].items) {
            const Instance *sr = inst(srref.i);
            if (!sr || sr->args.size() < 4) {
                lose_unreadable(srref.i);
                continue;
            }
            std::string_view id = rep_id(sr);
            if (is_2d_only(id))
                continue; // 2D reps are never rendered in 3D
            if (has_body && is_axis(id))
                continue; // a body exists -> the Axis is only a reference line, skip it
            for (const Value &item : sr->args[3].items)
                if (item.is_ref())
                    item_ids.push_back(item.i);
        }
        // Resolve only after collecting: resolve_item may drop cache_ mid-shell (enable_cache_bounding,
        // every 1024 faces), which frees `pds`, every `sr` and `p` itself -- so nothing parsed above is
        // touched again; `p` is looked up anew below.
        for (long iid : item_ids)
            resolve_item(iid, root);
        place_body(root);
        if (body_over_) { // loss_ says why it is empty
            root.recognized_empty = false;
            return root;
        }
        p = inst(pid);
        if (!p)
            return root;
        // Presentation colour (IfcStyledItem -> IfcSurfaceStyle -> IfcColourRgb) — keyed on the rep
        // item id, so it rides the same StepRootMeta.has_color/color rails the STEP path already uses.
        build_colour_map();
        if (!colour_map_.empty()) {
            std::array<float, 4> rgba;
            long keys[] = {solid_src_, 0};
            for (long iid : item_ids)
                if (find_item_colour(iid, rgba)) {
                    root.has_color = true;
                    root.cr = rgba[0];
                    root.cg = rgba[1];
                    root.cb = rgba[2];
                    root.ca = rgba[3];
                    break;
                }
            if (!root.has_color)
                for (long k : keys)
                    if (k > 0 && find_item_colour(k, rgba)) {
                        root.has_color = true;
                        root.cr = rgba[0];
                        root.cg = rgba[1];
                        root.cb = rgba[2];
                        root.ca = rgba[3];
                        break;
                    }
        }
        // Spatial-structure path (Project -> Site -> Storey -> product), for the scene tree. Only emit
        // when there's a real ancestor chain (size>1); a bare product level carries no hierarchy.
        {
            auto path = product_path(pid, *p);
            if (path.size() > 1)
                root.instance_paths.push_back(std::move(path));
        }
        // A product mixing >1 distinct solid (or brep+procedural) doesn't fit the single-solid root
        // model. A swept solid is what stays of it here, wherever it stands among the items;
        // resolve_product() leaves the product for OCC altogether.
        if (mixed_) {
            lose(0, "several solids, or a solid and faces, in one body");
            root.faces.clear();
            root.shells.clear();
            root.extrusion = nullptr;
            root.revolve = nullptr;
            root.boolean = nullptr;
        }
        // A curve beside a solid: the solid is the body. The consumers take a root with polylines for a
        // curve-only one, so leaving them there would hide the solid.
        if (!root.polylines.empty() &&
            (!root.faces.empty() || root.extrusion || root.revolve || root.sweep || root.boolean)) {
            loss_.add(0, "a curve beside the solid", false);
            root.polylines.clear();
        }
        // IfcRelVoidsElement: subtract each opening element's solid (a hole/recess) from this host. The
        // opening geometry is in the OPENING element's local frame; move it into THIS host's local frame
        // (inverse(host placement) * opening placement) before the difference — the host's placement is
        // applied to the whole result below. Face-set openings (no single frame to move) are lost.
        if (auto vit = voids_.find(pid); vit != voids_.end()) {
            SolidItemN base = root_to_solid(root);
            if (solid_ok(base)) {
                std::array<float, 16> host_inv = rigid_inverse(object_placement(ref_arg(*p, 5)));
                begin_openings();
                const TurnedLoops of_body = loops_;
                SolidItemN acc = base;
                std::vector<Cut> cuts;
                std::vector<std::vector<long>> bodies;
                std::unordered_map<long, size_t> uses; // how many openings have the item
                for (long opid : vit->second) {
                    bodies.push_back(body_items(opid));
                    if (!bodies.back().empty())
                        ++uses[bodies.back()[0]];
                }
                // The host's own mapped items: the cutter goes back through a single one, and the copies of
                // several are placed and joined first, as each opening is somewhere else in each of them.
                HostFrame host;
                if (root.transforms.size() > 1 || (root.transforms.size() == 1 && !is_identity(root.transforms[0])))
                    host = host_frame(pid, base, root.transforms, acc);
                // Every cut is one of its copies then. Those of an uncut one are cheap, and counted before all others.
                const bool copied_host = asked_ > 0 && base.boolean;
                for (size_t k = 0; k < vit->second.size(); ++k) {
                    const long opid = vit->second[k];
                    const Instance *op = inst(opid);
                    if (!op) {
                        lose_unreadable(opid);
                        continue;
                    }
                    const std::vector<long> &body = bodies[k];
                    if (body.empty())
                        continue; // an opening with no body cuts nothing
                    const long bid = body[0];
                    if (body.size() > 1)
                        lose(opid, "all but the first item of an opening");
                    // The opening's placement BEFORE its solid resolves: that may drop cache_ (see above).
                    const std::array<float, 16> op_place = object_placement(ref_arg(*op, 5));
                    if (host.kind == HostFrame::Lost || (openings_over() && (copied_host || asking_.count(bid))))
                        continue;
                    const size_t asked = asked_;
                    const TurnedLoops before = loops_;
                    const auto own_loops = [&] {
                        return TurnedLoops{loops_.turned - before.turned, loops_.unclear - before.unclear};
                    };
                    const std::array<float, 16> rel = mat_mul(host_inv, op_place);
                    const Instance *item = inst(bid);
                    if (host.kind == HostFrame::Through || (item && iequals(item->type, "IFCMAPPEDITEM"))) {
                        SolidItemN cut;
                        long once = 0;
                        if (cut_mapped_opening(opid, bid, solid_transform::widen(rel), host, cut, once))
                            cuts.push_back({std::move(cut), asked_ != asked, own_loops(), once});
                        if (asked_ != asked)
                            asking_.insert(bid);
                        continue;
                    }
                    const size_t told = loss_.calls, limits_told = over_calls_;
                    SolidItemN cut = resolve_solid_item(bid);
                    if (!solid_ok(cut) || over_calls_ != limits_told) {
                        lose_unless(told, bid);
                        continue;
                    }
                    if (uses[bid] > 1 && !take_copies(opid, bid, cut, asking_.count(bid)))
                        continue;
                    if (!xform_solid_item(cut, rel)) {
                        lose(opid, "an opening made of faces");
                        continue;
                    }
                    cuts.push_back({std::move(cut), asked_ != asked, own_loops()});
                }
                if (openings_over()) { // some of those that ask for copies would be arbitrary ones
                    std::erase_if(cuts, [&](const Cut &c) { return copied_host || c.asks || asking_.count(c.once); });
                    loops_ = of_body; // of those that are cut, for the same reason
                    for (const Cut &c : cuts)
                        loops_.add(c.loops);
                }
                for (Cut &c : cuts)
                    acc = combine(0, std::move(acc), std::move(c.cutter)); // difference
                if (!cuts.empty()) {
                    root.faces.clear();
                    root.shells.clear();
                    root.extrusion = nullptr;
                    root.revolve = nullptr;
                    root.sweep = nullptr;
                    root.boolean = acc.boolean;
                    if (host.kind == HostFrame::Joined)
                        root.transforms.clear(); // they are in the geometry now
                }
            }
        }
        // Compose the product's world placement (IfcLocalPlacement chain) onto every instance — the
        // geometry rep is in the element's local frame; ObjectPlacement positions it in the world.
        if (!root.faces.empty() || root.extrusion || root.revolve || root.boolean || root.sweep) {
            p = inst(pid); // the openings above may have dropped cache_
            if (!p)
                return root;
            std::array<float, 16> objp = object_placement(ref_arg(*p, 5)); // ObjectPlacement = arg 5
            if (!is_identity(objp)) {
                if (root.transforms.empty())
                    root.transforms.push_back(objp);
                else
                    for (auto &m : root.transforms)
                        m = mat_mul(objp, m);
            }
        }
        // Any other matrix is the consumers' to apply: a mesh takes it as it is, the STEP writer writes the
        // solid's definition or its surfaces under it. One that flattens leaves no solid.
        if (root.polylines.empty() && std::any_of(root.transforms.begin(), root.transforms.end(), may_flatten))
            drop_flattened(root);
        if (!loss_.empty())
            root.recognized_empty = false; // nothing left, but not on purpose
        root.loops = loops_;
        return root;
    }

    // The product's IFC GlobalId (arg 0 of any rooted entity). Empty when unparsable.
    std::string product_guid(long pid) {
        const Instance *p = inst(pid);
        if (p && !p->args.empty() && p->args[0].kind == adacpp::step::Kind::Str)
            return std::string(p->args[0].s);
        return {};
    }
    // The product's Name (arg 2 of an IfcRoot) and entity type, for reports. Empty when absent.
    std::string product_name(long pid) {
        const Instance *p = inst(pid);
        if (p && p->args.size() > 2 && p->args[2].kind == adacpp::step::Kind::Str)
            return spf::read_text(p->args[2].s);
        return {};
    }
    std::string product_type(long pid) {
        const Instance *p = inst(pid);
        return p ? std::string(p->type) : std::string();
    }

    // What a product IS, without building what it looks like (see MemberInfo).
    //
    // Reads three things off the representations a structural product carries: the Axis
    // representation (a two-point polyline -- the member's reference line, which is what a joint
    // is found between), and from the body's IfcExtrudedAreaSolid its swept area's profile and its
    // depth. A product with no Axis gets one derived from that extrusion instead, because a beam
    // written without a reference line still runs from its extrusion's origin along its direction
    // -- and a consumer asking "what meets what" cannot tell the two authoring styles apart.
    MemberInfo product_member(long pid) {
        MemberInfo m;
        loss_.clear(); // profile_face below records into it, and nothing here reads it
        path_ = {};
        const Instance *p = inst(pid);
        if (!p)
            return m;
        m.id = (int) pid;
        m.ifc_class = p->type;
        m.guid = product_guid(pid);
        m.name = name_of(*p);
        // IfcRoot.Description (arg 3), IfcObject.ObjectType (arg 4), IfcElement.Tag (arg 7).
        auto text_arg = [&](size_t i) -> std::string {
            return (p->args.size() > i && p->args[i].kind == adacpp::step::Kind::Str) ? spf::read_text(p->args[i].s)
                                                                                      : std::string{};
        };
        m.description = text_arg(3);
        m.object_type = text_arg(4);
        m.tag = text_arg(7);
        m.placement = object_placement(ref_arg(*p, 5)); // ObjectPlacement = arg 5
        m.placement_d = object_placement_d(ref_arg(*p, 5));
        fill_material(pid, m);
        fill_psets(pid, m);

        p = inst(pid);
        if (!p)
            return m;
        const Instance *pds = inst(ref_arg(*p, 6)); // Representation = arg 6
        if (!pds || pds->args.size() < 3)
            return m;

        const double us = unit_scale_cached();
        auto to_world = [&](const Vec3 &v) {
            const auto &M = m.placement; // column-major
            return std::array<double, 3>{
                (M[0] * v.x + M[4] * v.y + M[8] * v.z + M[12]) * us,
                (M[1] * v.x + M[5] * v.y + M[9] * v.z + M[13]) * us,
                (M[2] * v.x + M[6] * v.y + M[10] * v.z + M[14]) * us,
            };
        };

        Vec3 ext_o{0, 0, 0}, ext_d{0, 0, 1};
        bool have_extrusion = false;
        for (const Value &srref : pds->args[2].items) {
            const Instance *sr = inst(srref.i);
            if (!sr || sr->args.size() < 4)
                continue;
            std::string_view rid = sr->args[1].kind == adacpp::step::Kind::Str ? sr->args[1].s : std::string_view{};
            for (const Value &item : sr->args[3].items) {
                if (!item.is_ref())
                    continue;
                const Instance *it = inst(item.i);
                if (!it)
                    continue;
                // A member cut by planar half-spaces is its swept solid inside one clipping result
                // per cut. Read the member from the solid and report the cuts beside it, rather
                // than skipping the body: the member is still the member, only shorter.
                std::vector<MemberInfo::HalfSpaceCut> cuts;
                if (rid != "Axis" && is_boolean_type(it->type)) {
                    long inner = split_half_space_clips(item.i, cuts, us);
                    if (!inner)
                        continue; // a boolean that is not a chain of half-space clips: not a member body
                    it = inst(inner);
                    if (!it)
                        continue;
                }
                if (rid == "Axis" && iequals(it->type, "IFCPOLYLINE") && !it->args.empty() && it->args[0].is_list()) {
                    const auto &pts = it->args[0].items;
                    if (pts.size() >= 2 && pts.front().is_ref() && pts.back().is_ref()) {
                        // First and last, not first and second: the reference line of a curved or
                        // multi-segment member still RUNS between its ends.
                        m.p1 = to_world(point(pts.front().i));
                        m.p2 = to_world(point(pts.back().i));
                        m.has_axis = true;
                    }
                } else if (iequals(it->type, "IFCEXTRUDEDAREASOLID") && it->args.size() >= 4) {
                    const Instance *prof = inst(ref_arg(*it, 0));
                    if (prof) {
                        m.profile_type = prof->type;
                        if (prof->args.size() > 1 && prof->args[1].kind == adacpp::step::Kind::Str)
                            m.profile_name = spf::read_text(prof->args[1].s);
                    }
                    m.depth = it->args[3].as_double() * us;
                    long pos = ref_arg(*it, 1);
                    if (pos > 0) {
                        Frame pf = axis2(pos);
                        ext_o = pf.o;
                        // LOCAL, not world: the world transform is already reported as `placement`,
                        // and a consumer rebuilding a plate needs the swept plane in the frame its
                        // outline is expressed in -- multiplying one by the other here would leave
                        // it no way to take them apart again.
                        m.pos_origin = {pf.o.x * us, pf.o.y * us, pf.o.z * us};
                        m.pos_axis = {pf.z.x, pf.z.y, pf.z.z};
                        m.pos_ref = {pf.x.x, pf.x.y, pf.x.z};
                        m.has_position = true;
                    }
                    long d = ref_arg(*it, 2);
                    if (d > 0) {
                        ext_d = dir(d);
                        m.extrude_dir = {ext_d.x, ext_d.y, ext_d.z};
                    }
                    const long prof_id = ref_arg(*it, 0);
                    // The outline, through the SAME profile walk the geometry path uses -- so a
                    // consumer's plate has the boundary the renderer would have drawn, rather than
                    // a second interpretation of the same entities.
                    if (auto pf_face = profile_face(prof_id)) {
                        for (const Vec3 &pt : corners_of(*pf_face))
                            m.outline.push_back({pt.x * us, pt.y * us});
                    }
                    fill_profile(prof_id, m, us);
                    m.cuts = std::move(cuts);
                    have_extrusion = true;
                }
            }
        }
        if (!m.has_axis && have_extrusion) {
            const double depth_local = us > 0 ? m.depth / us : m.depth;
            m.p1 = to_world(ext_o);
            m.p2 = to_world(Vec3{ext_o.x + ext_d.x * depth_local, ext_o.y + ext_d.y * depth_local,
                                 ext_o.z + ext_d.z * depth_local});
            m.has_axis = true;
        }
        return m;
    }

    static bool is_boolean_type(std::string_view t) {
        return iequals(t, "IFCBOOLEANCLIPPINGRESULT") || iequals(t, "IFCBOOLEANRESULT");
    }

    // A body written as one IfcBooleanClippingResult(.DIFFERENCE., <body so far>, IfcHalfSpaceSolid)
    // per cut: the id of the solid at the bottom of the chain, with the cuts in the order they were
    // applied (innermost first). 0 when the body is any other boolean -- a union, a solid operand, a
    // BOUNDED half-space -- because reading part of such a boolean as the member would be a wrong
    // member, not a partial one. Only the exact IfcHalfSpaceSolid over an IfcPlane is a cut here.
    long split_half_space_clips(long body, std::vector<MemberInfo::HalfSpaceCut> &cuts, double us) {
        cuts.clear();
        int guard = 0;
        while (guard++ < 256) {
            const Instance *b = inst(body);
            if (!b)
                return 0;
            if (!is_boolean_type(b->type))
                break;
            // (Operator, FirstOperand, SecondOperand)
            if (!iequals(b->type, "IFCBOOLEANCLIPPINGRESULT") || b->args.size() < 3 ||
                b->args[0].kind != adacpp::step::Kind::Enum || b->args[0].s != "DIFFERENCE")
                return 0;
            const long first = ref_arg(*b, 1);
            const Instance *hs = inst(ref_arg(*b, 2));
            if (!first || !hs || !iequals(hs->type, "IFCHALFSPACESOLID") || hs->args.size() < 2)
                return 0;
            // IfcHalfSpaceSolid(BaseSurface, AgreementFlag)
            const long plane_id = ref_arg(*hs, 0);
            const bool agreement = !(hs->args[1].kind == adacpp::step::Kind::Enum && hs->args[1].s == "F");
            const Instance *pl = inst(plane_id);
            if (!pl || !iequals(pl->type, "IFCPLANE"))
                return 0;
            Frame f = axis2(ref_arg(*pl, 0)); // IfcPlane(Position)
            MemberInfo::HalfSpaceCut c;
            c.origin = {f.o.x * us, f.o.y * us, f.o.z * us};
            c.normal = {f.z.x, f.z.y, f.z.z};
            c.xdir = {f.x.x, f.x.y, f.x.z};
            c.agreement = agreement;
            cuts.push_back(c);
            body = first;
        }
        std::reverse(cuts.begin(), cuts.end());
        return body;
    }

    // The swept profile as a section reader needs it: its curves with their arcs, its parametric
    // length attributes, and the property sets attached to it.
    void fill_profile(long prof_id, MemberInfo &m, double us) {
        const Instance *prof = inst(prof_id);
        if (!prof)
            return;
        build_material_maps(); // also collects IfcProfileProperties
        if (iequals(prof->type, "IFCARBITRARYCLOSEDPROFILEDEF") ||
            iequals(prof->type, "IFCARBITRARYPROFILEDEFWITHVOIDS")) {
            // (ProfileType, ProfileName, OuterCurve[, InnerCurves])
            read_profile_curve(ref_arg(*prof, 2), m.outer_curve, us);
            prof = inst(prof_id);
            if (prof && prof->args.size() > 3 && prof->args[3].is_list()) {
                std::vector<long> inner_ids;
                for (const Value &v : prof->args[3].items)
                    if (v.is_ref())
                        inner_ids.push_back(v.i);
                for (long cid : inner_ids) {
                    MemberInfo::ProfileCurve c;
                    read_profile_curve(cid, c, us);
                    m.inner_curves.push_back(std::move(c));
                }
            }
        } else {
            // Parametric profiles: their LENGTH attributes by IFC name (slopes are angles and stay out).
            // (ProfileType, ProfileName, Position, <attributes from index 3>)
            static const struct {
                const char *type;
                const char *names[8];
            } table[] = {
                {"IFCISHAPEPROFILEDEF",
                 {"OverallWidth", "OverallDepth", "WebThickness", "FlangeThickness", "FilletRadius",
                  "FlangeEdgeRadius"}},
                {"IFCTSHAPEPROFILEDEF",
                 {"Depth", "FlangeWidth", "WebThickness", "FlangeThickness", "FilletRadius", "FlangeEdgeRadius",
                  "WebEdgeRadius"}},
                {"IFCUSHAPEPROFILEDEF",
                 {"Depth", "FlangeWidth", "WebThickness", "FlangeThickness", "FilletRadius", "EdgeRadius"}},
                {"IFCLSHAPEPROFILEDEF", {"Depth", "Width", "Thickness", "FilletRadius", "EdgeRadius"}},
                {"IFCRECTANGLEPROFILEDEF", {"XDim", "YDim"}},
                {"IFCRECTANGLEHOLLOWPROFILEDEF",
                 {"XDim", "YDim", "WallThickness", "InnerFilletRadius", "OuterFilletRadius"}},
                {"IFCCIRCLEPROFILEDEF", {"Radius"}},
                {"IFCCIRCLEHOLLOWPROFILEDEF", {"Radius", "WallThickness"}},
            };
            for (const auto &row : table) {
                if (!iequals(prof->type, row.type))
                    continue;
                for (size_t k = 0; k < 8 && row.names[k]; ++k) {
                    const size_t ai = 3 + k;
                    if (ai < prof->args.size() && numeric(prof->args[ai]))
                        m.profile_params.emplace_back(row.names[k], prof->args[ai].as_double() * us);
                }
                break;
            }
        }
        auto it = profile_props_.find(prof_id);
        if (it != profile_props_.end())
            for (long set_id : it->second)
                read_property_set(set_id, 0, m.profile_properties);
    }

    // IfcPolyline / IfcIndexedPolyCurve as stated (points scaled to metres, segments verbatim).
    void read_profile_curve(long cid, MemberInfo::ProfileCurve &c, double us) {
        const Instance *in = inst(cid);
        if (!in)
            return;
        if (iequals(in->type, "IFCPOLYLINE")) {
            std::vector<long> ids;
            if (!in->args.empty() && in->args[0].is_list())
                for (const Value &pr : in->args[0].items)
                    if (pr.is_ref())
                        ids.push_back(pr.i);
            c.kind = "polyline";
            c.dim = 2;
            for (long id : ids) {
                const Instance *cp = inst(id);
                if (cp && !cp->args.empty() && cp->args[0].is_list() && cp->args[0].items.size() > 2)
                    c.dim = 3;
                Vec3 q = point(id);
                c.points.push_back({q.x * us, q.y * us, q.z * us});
            }
            return;
        }
        if (!iequals(in->type, "IFCINDEXEDPOLYCURVE"))
            return;
        // (Points=IfcCartesianPointList2D|3D(CoordList), Segments, SelfIntersect)
        const long pl_id = ref_arg(*in, 0);
        std::vector<std::pair<bool, std::vector<int>>> segs;
        bool has_segs = false;
        if (in->args.size() > 1 && in->args[1].is_list()) {
            has_segs = true;
            // Typed select values: [Keyword, List(List(indices))] pairs.
            const auto &items = in->args[1].items;
            for (size_t k = 0; k + 1 < items.size(); k += 2) {
                const Value &kw = items[k];
                const Value &al = items[k + 1];
                if (kw.kind != adacpp::step::Kind::Keyword || !al.is_list() || al.items.empty() ||
                    !al.items[0].is_list())
                    continue;
                std::vector<int> ix;
                for (const Value &iv : al.items[0].items)
                    ix.push_back((int) (iv.kind == adacpp::step::Kind::Int ? iv.i : (long) iv.as_double()));
                segs.emplace_back(iequals(kw.s, "IFCARCINDEX"), std::move(ix));
            }
        }
        const Instance *pl = inst(pl_id);
        if (!pl || pl->args.empty() || !pl->args[0].is_list())
            return;
        c.kind = "indexed";
        c.dim = iequals(pl->type, "IFCCARTESIANPOINTLIST3D") ? 3 : 2;
        for (const Value &row : pl->args[0].items)
            if (row.is_list() && row.items.size() >= 2)
                c.points.push_back({row.items[0].as_double() * us, row.items[1].as_double() * us,
                                    row.items.size() > 2 ? row.items[2].as_double() * us : 0.0});
        c.segments = std::move(segs);
        c.has_segments = has_segs;
    }

    // One (possibly typed) value starting at items[k]: a typed value is TWO adjacent Values, the type
    // keyword and a one-element list (step_part21.h). Returns how many Values it consumed.
    static size_t read_value(const std::vector<Value> &items, size_t k, MemberInfo::PropValue &out) {
        using K = MemberInfo::PropValue::Kind;
        out = MemberInfo::PropValue{};
        if (k >= items.size())
            return 0;
        const Value *v = &items[k];
        std::string_view type;
        size_t used = 1;
        if (v->kind == adacpp::step::Kind::Keyword && k + 1 < items.size() && items[k + 1].is_list()) {
            type = v->s;
            used = 2;
            if (items[k + 1].items.empty())
                return used;
            v = &items[k + 1].items[0];
        }
        switch (v->kind) {
        case adacpp::step::Kind::Str:
            out.kind = K::Text;
            out.s = spf::read_text(v->s);
            break;
        case adacpp::step::Kind::Int:
            // An integer literal is an integer only where the type says so (or states none): an
            // IFCREAL(1) written without its decimal point is still a real.
            if (type.empty() || iequals(type, "IFCINTEGER") || iequals(type, "IFCCOUNTMEASURE") ||
                iequals(type, "IFCPOSITIVEINTEGER")) {
                out.kind = K::Int;
                out.i = v->i;
            } else {
                out.kind = K::Real;
                out.d = (double) v->i;
            }
            break;
        case adacpp::step::Kind::Real:
            out.kind = K::Real;
            out.d = v->r;
            break;
        case adacpp::step::Kind::Enum:
            if (v->s == "T" || v->s == "F") {
                out.kind = K::Bool;
                out.b = v->s == "T";
            } else if (v->s != "U") {
                out.kind = K::Text;
                out.s = std::string(v->s);
            }
            break;
        default:
            break;
        }
        return used;
    }

    // IfcPropertySet(GlobalId, OwnerHistory, Name, Description, HasProperties) or
    // IfcProfileProperties(Name, Description, Properties, ProfileDefinition): `name_at` is the Name's
    // index (2 or 0); the property list follows the description. Single and list values only, the
    // two kinds a set of flat values can hold.
    void read_property_set(long set_id, int name_at, std::vector<std::pair<std::string, MemberInfo::PropSet>> &out) {
        const Instance *ps = inst(set_id);
        const size_t props_at = (size_t) name_at + 2;
        if (!ps || ps->args.size() <= props_at)
            return;
        std::string set_name =
            ps->args[name_at].kind == adacpp::step::Kind::Str ? spf::read_text(ps->args[name_at].s) : std::string();
        std::vector<long> prop_ids;
        if (ps->args[props_at].is_list())
            for (const Value &pr : ps->args[props_at].items)
                if (pr.is_ref())
                    prop_ids.push_back(pr.i);
        MemberInfo::PropSet set;
        for (long pid : prop_ids) {
            const Instance *pv = inst(pid);
            if (!pv || pv->args.size() < 3 || pv->args[0].kind != adacpp::step::Kind::Str)
                continue;
            std::string name = spf::read_text(pv->args[0].s);
            MemberInfo::PropValue val;
            if (iequals(pv->type, "IFCPROPERTYSINGLEVALUE")) {
                read_value(pv->args, 2, val); // (Name, Description, NominalValue, Unit)
            } else if (iequals(pv->type, "IFCPROPERTYLISTVALUE")) {
                val.kind = MemberInfo::PropValue::Kind::List; // (Name, Description, ListValues, Unit)
                if (pv->args[2].is_list()) {
                    const auto &items = pv->args[2].items;
                    for (size_t k = 0; k < items.size();) {
                        MemberInfo::PropValue e;
                        size_t used = read_value(items, k, e);
                        if (!used)
                            break;
                        val.items.push_back(std::move(e));
                        k += used;
                    }
                }
            } else {
                continue;
            }
            set.emplace_back(std::move(name), std::move(val));
        }
        out.emplace_back(std::move(set_name), std::move(set));
    }

    // The product's property sets (IfcRelDefinesByProperties -> IfcPropertySet). Quantity sets and
    // other definitions are not property sets and are left out.
    void fill_psets(long pid, MemberInfo &m) {
        build_material_maps();
        auto it = psets_of_.find(pid);
        if (it == psets_of_.end())
            return;
        for (long set_id : it->second) {
            const Instance *ps = inst(set_id);
            if (ps && iequals(ps->type, "IFCPROPERTYSET"))
                read_property_set(set_id, 2, m.psets);
        }
    }

    // object_placement in double precision (see MemberInfo::placement_d).
    std::array<double, 16> object_placement_d(long id, int depth = 0) {
        std::array<double, 16> I = {1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1};
        const Instance *in = inst(id);
        if (!in || depth > 64)
            return I;
        long axis_id = 0;
        if (iequals(in->type, "IFCLOCALPLACEMENT"))
            axis_id = ref_arg(*in, 1);
        else if (iequals(in->type, "IFCLINEARPLACEMENT"))
            axis_id = ref_arg(*in, 2);
        else
            return I;
        const long parent = ref_arg(*in, 0);
        std::array<double, 16> rel = I;
        if (axis_id) {
            Frame f = axis2(axis_id);
            rel = {f.x.x, f.x.y, f.x.z, 0, f.y.x, f.y.y, f.y.z, 0, f.z.x, f.z.y, f.z.z, 0, f.o.x, f.o.y, f.o.z, 1};
        }
        if (!parent)
            return rel;
        const std::array<double, 16> P = object_placement_d(parent, depth + 1);
        std::array<double, 16> R{};
        for (int c = 0; c < 4; ++c)
            for (int r = 0; r < 4; ++r) {
                double s = 0;
                for (int k = 0; k < 4; ++k)
                    s += P[k * 4 + r] * rel[c * 4 + k];
                R[c * 4 + r] = s;
            }
        return R;
    }

    std::unordered_map<long, std::vector<long>> psets_of_;      //!< product -> IfcRelDefinesByProperties sets
    std::unordered_map<long, std::vector<long>> profile_props_; //!< IfcProfileDef -> IfcProfileProperties

    double us_cache_ = -1.0; //!< see unit_scale_cached()
    bool mat_maps_built_ = false;
    std::unordered_map<long, long> material_of_;            //!< product -> RelatingMaterial
    std::unordered_map<long, std::vector<long>> mat_props_; //!< IfcMaterial -> property sets

    // Drop the statement/surface caches — called between products by the streaming
    // per-product consumer (IfcNgeomStream) so memory stays bounded on large files.
    void clear_cache() {
        adacpp::step::clear_working_map(cache_);
        adacpp::step::clear_working_map(surf_cache_);
        recent_.clear();
    }
    // The buckets of those caches: what the next clear_cache() has to visit at most.
    size_t cache_buckets() const {
        return cache_.bucket_count() + surf_cache_.bucket_count();
    }

    // Bound cache_ MID-product for a huge single-product shell: drop the parsed Part-21 statements
    // (NOT the built-geometry surf_cache_) every 1024 faces so a 61k-face brep doesn't pile up
    // hundreds of MB of parsed face/bound/loop/edge/vertex entities during its one resolve — the IFC
    // analogue of the STEP reader's enable_parse_cache_bounding (see step_reader.h). Faces re-parse
    // their sub-entities on demand via the pread offset index. Enable ONLY on a single-threaded
    // (phase-A) resolver; the concurrent phase-B pool leaves it off and bounds via clear_cache() per
    // product. A no-op for products under 1024 faces (the mid-shell clear never fires).
    void enable_cache_bounding() {
        bound_cache_ = true;
    }

    // Whether the body of the product was over a limit, and is left out whole. loss() says which.
    bool body_over() const {
        return body_over_;
    }
    // What the faces of the window had, for who joins the windows: a body may have too many corners in all of them and
    // in none by itself.
    limits::Corners::Log take_corner_log() {
        return corners_.take_log();
    }
    // loss() of a body that has too many, by the record that was too much.
    static ProductLoss too_many_corners(long id) {
        ProductLoss loss;
        loss.add(id, TOO_MANY_CORNERS, true);
        return loss;
    }
    // Build only faces [lo, hi) of the next resolve_product_partial's shells and polygonal face sets (counted in
    // resolve order across all its items). The sharded browser path splits ONE huge product across
    // workers this way; see IfcGlbShard. root_faces_seen() reports the count the last resolve walked,
    // which equals the product's face count when every face came through this path (the shard's
    // prepare() only splits such products).
    void set_face_window(size_t lo, size_t hi) {
        face_lo_ = lo;
        face_hi_ = hi;
    }
    // Of the faces in the window only those whose records are in `records`, until clear_face_window().
    void set_face_window(size_t lo, size_t hi, const std::unordered_set<int64_t> &records) {
        set_face_window(lo, hi);
        face_records_ = &records;
    }
    void clear_face_window() {
        face_lo_ = 0;
        face_hi_ = (size_t) -1;
        face_records_ = nullptr;
    }
    size_t root_faces_seen() const {
        return face_seen_;
    }
    // The face count of product `pid` when it can be split by face range -- a pure face-set body whose
    // every face comes through the windowed path (shells, polygonal face sets): no procedural item, no
    // triangulated face set, no boolean, no opening to subtract, not a mixed product -- else 0. Builds no faces, so
    // that a boolean comes to nothing here and its operand's faces are counted: a slice would cut a part of the
    // operand.
    size_t splittable_faces(long pid) {
        set_face_window(0, 0);
        NgeomRoot r = resolve_product_partial(pid);
        clear_face_window();
        clear_cache();
        const bool pure = !body_over_ && !mixed_ && !boolean_ && !voids_.count(pid) && r.faces.empty() &&
                          !r.extrusion && !r.revolve && !r.sweep && !r.boolean && r.polylines.empty();
        return pure ? face_seen_ : 0;
    }

    // Build the expensive, read-only, cross-product metadata (colour + spatial-hierarchy maps) ONCE on
    // a master resolver so parallel workers can share it via copy_metadata_from instead of each
    // rebuilding it (both scan every entity in the file). clear_cache() must not wipe these.
    void build_metadata() {
        build_colour_map();
        build_rel_maps();
    }
    // Share the master's read-only metadata into this (worker) resolver. The per-product transient
    // state (statement/surface caches, pread scratch, solid_src_/mixed_) stays per-thread; only idx_
    // (const, pread-safe) and these maps are shared, so each worker resolves independently.
    void copy_metadata_from(const IfcResolver &m) {
        colour_map_ = m.colour_map_;
        colour_map_built_ = m.colour_map_built_;
        contained_of_ = m.contained_of_;
        parent_of_ = m.parent_of_;
        voids_ = m.voids_;
        openings_ = m.openings_;
        rel_maps_built_ = m.rel_maps_built_;
        angle_scale_ = m.angle_scale_;
    }
    // The same maps through a file (see the STEP Resolver's save_metadata): for workers that share no
    // memory with the master.
    void save_metadata(adacpp::step::binio::Out &o) const {
        o.map(colour_map_);
        o.pod(colour_map_built_);
        o.map(contained_of_);
        o.map(parent_of_);
        o.map(voids_);
        o.set(openings_);
        o.pod(rel_maps_built_);
        o.pod(angle_scale_);
    }
    bool load_metadata(adacpp::step::binio::In &in) {
        in.map(colour_map_);
        in.pod(colour_map_built_);
        in.map(contained_of_);
        in.map(parent_of_);
        in.map(voids_);
        in.set(openings_);
        in.pod(rel_maps_built_);
        in.pod(angle_scale_);
        return (bool) in;
    }

    // Cheap LPT cost proxy for a product: the face count of its body representation's brep items
    // (a few index derefs down product -> IfcProductDefinitionShape -> IfcShapeRepresentation ->
    // Items -> brep -> shell, no geometry built). Procedural items (swept/CSG/mapped) get a small
    // constant — they rarely dominate an IFC tessellation the way a dense brep does. Call
    // clear_cache() after the batch.
    size_t product_cost(long pid) {
        const Instance *p = inst(pid);
        if (!p)
            return 1;
        const Instance *pds = inst(ref_arg(*p, 6));
        if (!pds || pds->args.size() < 3 || !pds->args[2].is_list())
            return 1;
        size_t cost = 0;
        path_ = {};
        cost_items_ = 0;
        for (const Value &srref : pds->args[2].items) {
            const Instance *sr = inst(srref.i);
            if (!sr || sr->args.size() < 4 || !sr->args[3].is_list())
                continue;
            std::string_view id = (sr->args.size() > 1 && sr->args[1].kind == adacpp::step::Kind::Str)
                                      ? sr->args[1].s
                                      : std::string_view{};
            if (id == "FootPrint" || id == "Annotation" || id == "Profile" || id == "Plan" || id == "Box" ||
                id == "Axis")
                continue; // 2D / reference reps are not tessellated
            for (const Value &itref : sr->args[3].items)
                if (const Instance *it = inst(itref.i))
                    cost += item_face_count(it);
        }
        return cost ? cost : 1;
    }

private:
    // Face count of one representation item (brep -> shell face list; procedural -> small constant).
    size_t item_face_count(const Instance *it, int depth = 0) {
        std::string_view t = it->type;
        const adacpp::step::RecordPath::Step on(path_, it->id);
        if (!on || ++cost_items_ > limits::MAX_COST_ITEMS)
            return 0;
        if (depth < 4 && iequals(t, "IFCMAPPEDITEM")) {
            // MappingSource (IfcRepresentationMap) -> MappedRepresentation (arg 1) -> Items (arg 3): a
            // mapped brep costs what the brep costs -- repeated geometry is often written this way.
            const Instance *rm = inst(ref_arg(*it, 0));
            const Instance *sr = rm ? inst(ref_arg(*rm, 1)) : nullptr;
            size_t n = 0;
            if (sr && sr->args.size() > 3 && sr->args[3].is_list())
                for (const Value &v : sr->args[3].items) {
                    if (cost_items_ > limits::MAX_COST_ITEMS)
                        break;
                    if (const Instance *sub = v.is_ref() ? inst(v.i) : nullptr)
                        n += item_face_count(sub, depth + 1);
                }
            return n ? n : 4;
        }
        if (depth < 4 && (iequals(t, "IFCBOOLEANRESULT") || iequals(t, "IFCBOOLEANCLIPPINGRESULT"))) {
            const long a = ref_arg(*it, 1), b = ref_arg(*it, 2);
            size_t n = 0;
            if (const Instance *op = inst(a))
                n += item_face_count(op, depth + 1);
            if (const Instance *op = inst(b))
                n += item_face_count(op, depth + 1);
            return n ? n : 4;
        }
        if (iequals(t, "IFCADVANCEDBREP") || iequals(t, "IFCFACETEDBREP")) {
            const Instance *sh = inst(ref_arg(*it, 0));
            return (sh && !sh->args.empty() && sh->args[0].is_list()) ? sh->args[0].items.size() : 1;
        }
        if (iequals(t, "IFCSHELLBASEDSURFACEMODEL") || iequals(t, "IFCFACEBASEDSURFACEMODEL")) {
            size_t n = 0;
            if (!it->args.empty() && it->args[0].is_list())
                for (const Value &sh : it->args[0].items)
                    if (const Instance *s = inst(sh.i))
                        if (!s->args.empty() && s->args[0].is_list())
                            n += s->args[0].items.size();
            return n ? n : 1;
        }
        return 4; // procedural (extrusion / revolve / sweep / CSG / mapped) — cheap-ish default
    }

    const StreamIndex &idx_;
    size_t cost_items_ = 0; // that item_face_count has looked at for one product
    std::unordered_map<long, std::pair<std::string, Instance>> cache_;
    std::unordered_map<long, std::shared_ptr<Surface>> surf_cache_;
    bool bound_cache_ = false; // enable_cache_bounding(): drop cache_ mid-shell on huge products
    size_t face_lo_ = 0, face_hi_ = (size_t) -1, face_seen_ = 0; // set_face_window
    const std::unordered_set<int64_t> *face_records_ = nullptr;
    unsigned shell_seen_ = 0;  // ShellN::number of the next shell
    TurnedLoops loops_;        // of the product being read
    std::vector<long> recent_; // ids parsed while bounding is on, in order (iter_faces_bounded's marks)
    std::string pread_scratch_;
    long solid_src_ = 0;            // entity id of the one solid this product carries (mapped instances share it)
    bool in_curve_item_ = false;    // resolving a curve that is itself an item: its losses are a curve's
    std::vector<long> mapped_path_; // the mapped items being resolved, each inside the one before
    size_t nested_mapped_ = 0;      // how many mapped items inside another this product has had resolved
    bool mapped_over_ = false;      // ... which was more than it may have
    // Where an item of the body stands: once for each time it is used, in the order they are resolved.
    struct ItemUse {
        enum Kind { Solid, Faces, Curve } kind = Solid;
        bool placed = false; // by a mapped item; else `matrix` is the identity
        long id = 0;
        size_t from = 0, count = 0; // its faces in the root, stated by its first use
        std::array<float, 16> matrix = {1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1};
    };
    std::vector<ItemUse> uses_;
    // The items whose faces the root has: used again, only their placement is new. With how many each has, also of
    // those outside of a face window: each window has to come to the same limits.
    std::map<long, size_t> face_items_;
    uint64_t placed_faces_ = 0;     // of all uses
    bool boolean_ = false;          // a boolean was met, also one that came to nothing
    bool mixed_ = false;            // product has >1 distinct solid / mixes brep+procedural -> skip (OCC)
    ProductLoss loss_;              // of the product being resolved
    adacpp::step::RecordPath path_; // of it: the records that can lead to one of their own kind
    limits::Pieces<std::vector<Vec3>> path_pieces_; // of the path being read
    limits::Pieces<ArcOutline> outline_pieces_;     // of the outline being read
    limits::Corners corners_;                       // of its faces, and the points of its curves
    bool corners_over_ = false;                     // ... which are too many
    // Over a limit: the body, which is left out whole, or something of an opening, which isn't cut then.
    bool body_over_ = false, in_openings_ = false;
    size_t over_calls_ = 0; // how often lose_over() ran
    // What the openings ask for that is counted for all of them together, and the items that did.
    size_t asked_ = 0;
    std::unordered_set<long> asking_;
    std::set<long> lost_items_; // the items of it that no solid came of
    // In the copies that its openings take: the solids of cut ones, the uncut ones, and the corners of both.
    uint64_t copied_ = 0, copied_uncut_ = 0, copied_corners_ = 0;
    std::unordered_set<long> placed_once_; // the solids that an opening has placed without asking for a copy
    const char *misfit_ = nullptr;         // a size in its profile that had to be made to fit the others
    std::vector<DroppedProduct> dropped_;  // the first products resolve_product() withheld (report_dropped)
    std::vector<DroppedProduct> misfits_;  // ... and those of which it changed a size (misfit)
    size_t n_misfits_ = 0;
    size_t n_dropped_ = 0;     // how many there were
    double angle_scale_ = 0.0; // radians per model plane-angle unit (0 => not yet computed)
    std::unordered_map<long, std::array<float, 4>> colour_map_; // rep-item id -> rgba (IfcStyledItem)
    bool colour_map_built_ = false;
    std::unordered_map<long, long> contained_of_;       // product -> containing spatial element (IfcRelContained…)
    std::unordered_map<long, long> parent_of_;          // child -> aggregating parent (IfcRelAggregates)
    std::unordered_map<long, std::vector<long>> voids_; // host element -> opening elements (IfcRelVoidsElement)
    std::unordered_set<long> openings_;                 // opening element ids (cut from host, not rendered standalone)
    bool rel_maps_built_ = false;

    // Record a part of the product that the root will not hold.
    void lose(long id, std::string what) {
        loss_.add(id, std::move(what), !in_curve_item_);
    }
    // ... whose reason is only that its entity isn't one the reader can turn into geometry.
    void lose_unreadable(long id) {
        const Instance *in = inst(id);
        lose(id, in ? "unreadable " + std::string(in->type) : std::string("a missing entity"));
    }
    // ... whose reason is that its record leads back to itself.
    void lose_circular(long id) {
        const Instance *in = inst(id);
        lose(id, "a circular reference by an " + std::string(in ? in->type : std::string_view("entity")));
    }
    // ... whose reason is that it is over a limit (amount_limits.h). What it is part of would be another solid without.
    // Also of a curve: a drawing leaves those out by design, but says nothing of them then.
    void lose_over(long id, std::string what) {
        loss_.add(id, std::move(what), true);
        body_over_ |= !in_openings_;
        ++over_calls_;
    }
    static constexpr const char *TOO_MANY_CORNERS = "too many repeated pieces in a body";
    void lose_repeated(long id, const char *of) {
        lose_over(id, std::string("too many repeated pieces in ") + of);
    }
    // Count the corners of a face or a loop, or the points of a curve. False if they are too many.
    bool take_corners(long id, size_t corners) {
        asked_ += in_openings_;
        if (!corners_over_ && corners_.too_many(id, corners)) {
            corners_over_ = true;
            lose_over(id, TOO_MANY_CORNERS);
        }
        return !corners_over_;
    }
    // ... unless a nested read has said why since loss_.calls was `told`.
    void lose_unless(size_t told, long id) {
        if (loss_.calls == told)
            lose_unreadable(id);
    }

    const Instance *inst(long id) {
        if (id <= 0)
            return nullptr;
        auto it = cache_.find(id);
        if (it != cache_.end())
            return &it->second.second;
        std::string_view stmt = idx_.statement_bytes(id, pread_scratch_);
        if (stmt.empty())
            return nullptr;
        auto &slot = cache_[id];
        slot.first.assign(stmt.data(), stmt.size());
        try {
            if (!adacpp::step::parse_statement(slot.first, slot.second)) {
                cache_.erase(id);
                return nullptr;
            }
        } catch (...) { // the next lookup must fail too, not find half a record
            cache_.erase(id);
            throw;
        }
        if (bound_cache_)
            recent_.push_back(id); // evictable by an enclosing iter_faces_bounded
        return &slot.second;
    }
    // Cheap type token of #id without a full parse.
    std::string_view type_of(long id, std::string &scratch) {
        if (idx_.has_types()) // recorded by the scan: no read at all
            return idx_.type_name(id);
        // The type token sits in the first few dozen bytes: read a short prefix, and fall back to the
        // whole statement only when the token runs off its end. The metadata, product and unit scans
        // call this for EVERY statement of the file.
        std::string_view s = idx_.statement_prefix(id, 128, scratch);
        std::string_view t = type_token(s);
        if (t.empty() ? s.find('=') != std::string_view::npos : (size_t) (t.data() - s.data()) + t.size() < s.size())
            return t; // a complex instance (no token), or a token the prefix ends after
        s = idx_.statement_bytes(id, scratch);
        return type_token(s);
    }
    static std::string_view type_token(std::string_view s) {
        size_t eq = s.find('=');
        if (eq == std::string_view::npos)
            return {};
        size_t p = eq + 1;
        while (p < s.size() && (s[p] == ' ' || s[p] == '\t')) // SPF allows whitespace after '='
            ++p;
        if (p < s.size() && s[p] == '(')
            return {}; // complex instance — not a root type we scan
        size_t q = p;
        while (q < s.size() && (std::isalnum((unsigned char) s[q]) || s[q] == '_'))
            ++q;
        return s.substr(p, q - p);
    }
    static long ref_arg(const Instance &in, size_t i) {
        return (i < in.args.size() && in.args[i].is_ref()) ? in.args[i].i : 0;
    }
    static double ad(const Instance *in, size_t i) { // numeric arg (0 if absent/$)
        return (in && i < in->args.size() &&
                (in->args[i].kind == adacpp::step::Kind::Real || in->args[i].kind == adacpp::step::Kind::Int))
                   ? in->args[i].as_double()
                   : 0.0;
    }
    static std::string name_of(const Instance &in) {
        // rooted entities: GlobalId, OwnerHistory, Name(arg2) ...
        if (in.args.size() > 2 && in.args[2].kind == adacpp::step::Kind::Str)
            return spf::read_text(in.args[2].s);
        return {};
    }
    // Display/picking id for a rooted entity: its Name (arg2) if set, else its GlobalId (arg0). Rebar
    // and assemblies frequently carry only a GlobalId (empty Name) -> naming the tree/picking by Name
    // alone yields blank nodes + empty selection; the Python from_ifc GLB keys on the guid instead, so
    // this mirrors it. Empty only when the entity has neither.
    static std::string name_or_guid(const Instance &in) {
        std::string n = name_of(in);
        if (!n.empty())
            return n;
        if (!in.args.empty() && in.args[0].kind == adacpp::step::Kind::Str)
            return std::string(in.args[0].s);
        return {};
    }

    // -- geometry -----------------------------------------------------------
    Vec3 point(long id) {
        const Instance *in = inst(id);
        if (!in || in->args.empty() || !in->args[0].is_list())
            return {0, 0, 0};
        const auto &c = in->args[0].items;
        return Vec3{c.size() > 0 ? c[0].as_double() : 0.0, c.size() > 1 ? c[1].as_double() : 0.0,
                    c.size() > 2 ? c[2].as_double() : 0.0};
    }
    Vec3 dir(long id) {
        const Instance *in = inst(id);
        if (!in || in->args.empty() || !in->args[0].is_list())
            return {0, 0, 1};
        const auto &c = in->args[0].items;
        Vec3 v{c.size() > 0 ? c[0].as_double() : 0.0, c.size() > 1 ? c[1].as_double() : 0.0,
               c.size() > 2 ? c[2].as_double() : 0.0};
        return v;
    }
    // IfcAxis2Placement3D(Location, Axis, RefDirection) -> Frame.
    Frame axis2(long id) {
        Frame f;
        const Instance *in = inst(id);
        if (!in)
            return f;
        if (in->args.size() > 0 && in->args[0].is_ref())
            f.o = point(in->args[0].i);
        Vec3 z{0, 0, 1}, x{1, 0, 0};
        if (in->args.size() > 1 && in->args[1].is_ref())
            z = dir(in->args[1].i);
        if (in->args.size() > 2 && in->args[2].is_ref())
            x = dir(in->args[2].i);
        return Frame::from_axis_ref(f.o, z, x);
    }
    static std::vector<double> reals(const Value &list) {
        std::vector<double> v;
        if (list.is_list())
            for (const Value &e : list.items)
                v.push_back(e.as_double());
        return v;
    }
    static std::vector<long> ints(const Value &list) {
        std::vector<long> v;
        if (list.is_list())
            for (const Value &e : list.items)
                v.push_back(e.i);
        return v;
    }
    std::vector<Vec3> point_list(const Value &list) {
        std::vector<Vec3> v;
        if (list.is_list())
            for (const Value &e : list.items)
                if (e.is_ref())
                    v.push_back(point(e.i));
        return v;
    }

    // The control points of a list; none when an entry isn't a reference, as the others would move up.
    std::vector<Vec3> control_points(const Value &list) {
        std::vector<Vec3> v = point_list(list);
        return v.size() == list.items.size() ? v : std::vector<Vec3>{};
    }

    std::shared_ptr<Curve> curve(long id) {
        const Instance *in = inst(id);
        if (!in)
            return nullptr;
        std::string_view t = in->type;
        if (iequals(t, "IFCLINE")) {
            Vec3 p = point(ref_arg(*in, 0));
            const Instance *vec = inst(ref_arg(*in, 1)); // IfcVector(Orientation, Magnitude)
            Vec3 d = vec ? dir(ref_arg(*vec, 0)) : Vec3{0, 0, 1};
            return std::make_shared<LineCurve>(p, d);
        }
        if (iequals(t, "IFCCIRCLE"))
            return std::make_shared<CircleCurve>(axis2(ref_arg(*in, 0)),
                                                 in->args.size() > 1 ? in->args[1].as_double() : 0.0);
        if (iequals(t, "IFCELLIPSE"))
            return std::make_shared<EllipseCurve>(axis2(ref_arg(*in, 0)),
                                                  in->args.size() > 1 ? in->args[1].as_double() : 0.0,
                                                  in->args.size() > 2 ? in->args[2].as_double() : 0.0);
        if (iequals(t, "IFCPOLYLINE"))
            return std::make_shared<PolylineCurve>(point_list(in->args.empty() ? Value{} : in->args[0]));
        if (iequals(t, "IFCBSPLINECURVEWITHKNOTS") || iequals(t, "IFCRATIONALBSPLINECURVEWITHKNOTS"))
            return bspline_curve(*in);
        return nullptr;
    }
    // IfcBSplineCurveWithKnots(Degree,CPs,Form,Closed,SelfIntersect,Mults,Knots,Spec[,Weights]).
    // Null when its numbers don't fit together (see make_bspline_curve).
    std::shared_ptr<Curve> bspline_curve(const Instance &in) {
        long deg = in.args.empty() ? 1 : in.args[0].i;
        std::vector<long> mult = ints(in.args.size() > 5 ? in.args[5] : Value{});
        std::vector<double> knots = reals(in.args.size() > 6 ? in.args[6] : Value{});
        const bool rational = iequals(in.type, "IFCRATIONALBSPLINECURVEWITHKNOTS");
        std::vector<double> w;
        if (rational && in.args.size() > 8)
            w = reals(in.args[8]);
        bool closed = in.args.size() > 3 && !(in.args[3].kind == adacpp::step::Kind::Enum && in.args[3].s == "F");
        return make_bspline_curve(deg, control_points(in.args.size() > 1 ? in.args[1] : Value{}), knots, mult,
                                  rational ? &w : nullptr, closed);
    }

    std::shared_ptr<Surface> surface(long id) {
        auto cit = surf_cache_.find(id);
        if (cit != surf_cache_.end())
            return cit->second;
        std::shared_ptr<Surface> s = build_surface(id);
        surf_cache_[id] = s;
        return s;
    }
    std::shared_ptr<Surface> build_surface(long id) {
        const Instance *in = inst(id);
        if (!in)
            return nullptr;
        std::string_view t = in->type;
        if (iequals(t, "IFCPLANE"))
            return std::make_shared<PlaneSurface>(axis2(ref_arg(*in, 0)));
        if (iequals(t, "IFCCYLINDRICALSURFACE"))
            return std::make_shared<CylinderSurface>(axis2(ref_arg(*in, 0)),
                                                     in->args.size() > 1 ? in->args[1].as_double() : 0.0);
        if (iequals(t, "IFCSPHERICALSURFACE"))
            return std::make_shared<SphereSurface>(axis2(ref_arg(*in, 0)),
                                                   in->args.size() > 1 ? in->args[1].as_double() : 0.0);
        if (iequals(t, "IFCTOROIDALSURFACE"))
            return std::make_shared<TorusSurface>(axis2(ref_arg(*in, 0)),
                                                  in->args.size() > 1 ? in->args[1].as_double() : 0.0,
                                                  in->args.size() > 2 ? in->args[2].as_double() : 0.0);
        if (iequals(t, "IFCSURFACEOFLINEAREXTRUSION")) {
            // (SweptCurve=IfcProfileDef, Position, ExtrudedDirection, Depth)
            std::shared_ptr<Curve> prof = profile_curve(ref_arg(*in, 0));
            Vec3 d = dir(ref_arg(*in, 2));
            double depth = in->args.size() > 3 ? in->args[3].as_double() : 1.0;
            if (prof)
                return std::make_shared<LinearExtrusionSurface>(prof, d, depth);
            return nullptr;
        }
        if (iequals(t, "IFCSURFACEOFREVOLUTION")) {
            // (SweptCurve, Position, AxisPosition=IfcAxis1Placement)
            std::shared_ptr<Curve> prof = profile_curve(ref_arg(*in, 0));
            const Instance *ax = inst(ref_arg(*in, 2));
            Vec3 loc = ax ? point(ref_arg(*ax, 0)) : Vec3{0, 0, 0};
            Vec3 ad = ax ? dir(ref_arg(*ax, 1)) : Vec3{0, 0, 1};
            if (prof)
                return std::make_shared<RevolutionSurface>(prof, loc, ad);
            return nullptr;
        }
        if (iequals(t, "IFCBSPLINESURFACEWITHKNOTS") || iequals(t, "IFCRATIONALBSPLINESURFACEWITHKNOTS"))
            return bspline_surface(*in);
        return nullptr;
    }
    std::shared_ptr<Curve> profile_curve(long profile_id) {
        // IfcArbitraryOpenProfileDef(.CURVE., $, Curve) -> arg 2 is the curve. Else treat as a curve.
        const Instance *in = inst(profile_id);
        if (!in)
            return nullptr;
        if (iequals(in->type, "IFCARBITRARYOPENPROFILEDEF"))
            return curve(ref_arg(*in, 2));
        return curve(profile_id);
    }
    // IfcBSplineSurfaceWithKnots(UDeg,VDeg,CPgrid,Form,UClosed,VClosed,SI,UMult,VMult,UKnots,VKnots,Spec[,Weights]).
    // Null when its numbers don't fit together (see make_bspline_surface).
    std::shared_ptr<Surface> bspline_surface(const Instance &in) {
        long ud = in.args.empty() ? 1 : in.args[0].i;
        long vd = in.args.size() > 1 ? in.args[1].i : 1;
        std::vector<std::vector<Vec3>> grid;
        if (in.args.size() > 2 && in.args[2].is_list())
            for (const Value &row : in.args[2].items)
                grid.push_back(control_points(row));
        std::vector<long> um = ints(in.args.size() > 7 ? in.args[7] : Value{});
        std::vector<long> vm = ints(in.args.size() > 8 ? in.args[8] : Value{});
        std::vector<double> uk = reals(in.args.size() > 9 ? in.args[9] : Value{});
        std::vector<double> vk = reals(in.args.size() > 10 ? in.args[10] : Value{});
        const bool rational = iequals(in.type, "IFCRATIONALBSPLINESURFACEWITHKNOTS");
        std::vector<std::vector<double>> w;
        if (rational && in.args.size() > 12 && in.args[12].is_list())
            for (const Value &row : in.args[12].items)
                w.push_back(reals(row));
        const bool u_closed =
            in.args.size() > 4 && !(in.args[4].kind == adacpp::step::Kind::Enum && in.args[4].s == "F");
        const bool v_closed =
            in.args.size() > 5 && !(in.args[5].kind == adacpp::step::Kind::Enum && in.args[5].s == "F");
        return make_bspline_surface(ud, vd, grid, uk, um, vk, vm, rational ? &w : nullptr, u_closed, v_closed);
    }

    OrientedEdgeN oriented_edge(long id) {
        OrientedEdgeN oe;
        const Instance *in = inst(id); // IfcOrientedEdge(*,*,EdgeElement,Orientation)
        if (!in)
            return oe;
        bool orient = !(in->args.size() > 3 && in->args[3].kind == adacpp::step::Kind::Enum && in->args[3].s == "F");
        const Instance *ec = inst(ref_arg(*in, 2)); // IfcEdgeCurve(Start,End,Geometry,SameSense)
        if (!ec)
            return oe;
        const Instance *v0 = inst(ref_arg(*ec, 0)), *v1 = inst(ref_arg(*ec, 1));
        Vec3 p0 = v0 ? point(ref_arg(*v0, 0)) : Vec3{0, 0, 0};
        Vec3 p1 = v1 ? point(ref_arg(*v1, 0)) : Vec3{0, 0, 0};
        bool same = !(ec->args.size() > 3 && ec->args[3].kind == adacpp::step::Kind::Enum && ec->args[3].s == "F");
        oe.record_id = (int) ref_arg(*in, 2);
        oe.geometry = curve(ref_arg(*ec, 2));
        oe.e_start = p0;
        oe.e_end = p1;
        oe.same_sense = same;
        oe.orientation = orient;
        oe.start = orient ? (same ? p0 : p1) : (same ? p1 : p0);
        oe.end = orient ? (same ? p1 : p0) : (same ? p0 : p1);
        return oe;
    }
    std::shared_ptr<LoopN> loop(long id) {
        auto lp = std::make_shared<LoopN>();
        lp->src_id = id;
        const Instance *in = inst(id);
        if (!in)
            return nullptr;
        if (iequals(in->type, "IFCPOLYLOOP")) {
            lp->is_poly = true;
            lp->polygon = point_list(in->args.empty() ? Value{} : in->args[0]);
            return lp->polygon.empty() ? nullptr : lp;
        }
        if (iequals(in->type, "IFCEDGELOOP")) {
            if (in->args.empty() || !in->args[0].is_list())
                return nullptr;
            for (const Value &oeref : in->args[0].items)
                if (oeref.is_ref())
                    lp->edges.push_back(oriented_edge(oeref.i));
            return lp->edges.empty() ? nullptr : lp;
        }
        return nullptr;
    }
    // Null when the face can't be read, which is then in loss_: a shell short of a face isn't the shell.
    std::shared_ptr<FaceSurfaceN> face(long id) {
        const size_t told = loss_.calls;
        std::shared_ptr<FaceSurfaceN> f = build_face(id);
        if (f)
            loops_.turned += turn_seam_bounds(f);
        else
            lose_unless(told, id);
        return f;
    }
    std::shared_ptr<FaceSurfaceN> build_face(long id) {
        const Instance *in = inst(id);
        if (!in)
            return nullptr;
        // IfcAdvancedFace / IfcFaceSurface (Bounds, FaceSurface, SameSense) carry an analytic surface;
        // a plain IfcFace (Bounds) is a bare polygon, which states no plane: it gets its loop's.
        bool analytic = iequals(in->type, "IFCADVANCEDFACE") || iequals(in->type, "IFCFACESURFACE");
        bool plain = iequals(in->type, "IFCFACE");
        if (!analytic && !plain)
            return nullptr;
        auto fc = std::make_shared<FaceSurfaceN>();
        if (analytic) {
            fc->surface = surface(ref_arg(*in, 1));
            if (!fc->surface) {
                const Instance *su = inst(ref_arg(*in, 1));
                lose(id, "a face on an unreadable " + (su ? std::string(su->type) : std::string("surface")));
                return nullptr;
            }
            fc->same_sense =
                !(in->args.size() > 2 && in->args[2].kind == adacpp::step::Kind::Enum && in->args[2].s == "F");
        } else {
            fc->same_sense = true;
        }
        if (in->args.empty() || !in->args[0].is_list())
            return nullptr;
        for (const Value &bref : in->args[0].items) {
            const Instance *b = inst(bref.i); // IfcFaceOuterBound/IfcFaceBound(Bound, Orientation)
            if (!b)
                return nullptr;
            FaceBoundN fb;
            fb.loop = loop(ref_arg(*b, 0));
            if (fb.loop && !take_corners(ref_arg(*b, 0), fb.loop->edges.size() + fb.loop->polygon.size()))
                return nullptr;
            if (!fb.loop) {
                const Instance *lp = inst(ref_arg(*b, 0));
                lose(id, "a face with an unreadable " + (lp ? std::string(lp->type) : std::string("bound")));
                return nullptr;
            }
            fb.orientation =
                !(b->args.size() > 1 && b->args[1].kind == adacpp::step::Kind::Enum && b->args[1].s == "F");
            // outer bound first
            if (iequals(b->type, "IFCFACEOUTERBOUND"))
                fc->bounds.insert(fc->bounds.begin(), fb);
            else
                fc->bounds.push_back(fb);
        }
        if (fc->bounds.empty())
            return nullptr;
        if (plain)
            set_plane_from_loop(*fc);
        return fc;
    }
    // Put a flat face that states no plane on the plane of its outer loop, the normal on the side the
    // loop runs counter-clockwise about. Corners on one line leave the plane open: it gets one that holds them.
    static void set_plane_from_loop(FaceSurfaceN &f) {
        const FaceBoundN &outer = f.bounds.front();
        std::vector<Vec3> pts = outer.loop->discretize(0.0, 0.35);
        if (!outer.orientation)
            std::reverse(pts.begin(), pts.end());
        f.surface = plane_of_polygon(pts);
        if (!f.surface) {
            const Vec3 o = pts.empty() ? Vec3{} : pts[0];
            Vec3 line{0, 0, 0};
            for (const Vec3 &p : pts)
                if ((p - o).norm() > line.norm())
                    line = p - o;
            const Vec3 across = Frame::from_axis_ref(o, line, Vec3{0, 0, 1}).x;
            f.surface = std::make_shared<PlaneSurface>(Frame::from_axis_ref(o, across, Vec3{1, 0, 0}));
        }
    }
    // An IfcProfileDef -> its outlines in one flat FaceSurfaceN (local XY, z=0), for a swept solid's SweptArea:
    // polygons where all sides are straight, else edges with the profile's own circles. Null, with the loss noted, for
    // a profile that isn't read. A size that doesn't fit the others is made to, and noted in misfit_.
    std::shared_ptr<FaceSurfaceN> profile_face(long pid, int depth = 0) {
        using Corners = std::vector<ArcOutline::Corner>;
        const Instance *in = inst(pid);
        if (!in)
            return nullptr;
        auto is = [&](const char *type) { return iequals(in->type, type); };
        auto rounded = [&](const Corners &corners) {
            bool fits = true;
            ArcOutline o = ArcOutline::rounded(corners, fits);
            if (!fits)
                misfit_ = "radius-too-large";
            return o;
        };
        // From here on the parameterized ones: (ProfileType, ProfileName, Position, sizes...), centred on Position.
        auto placed = [&](ArcOutline outer, std::vector<ArcOutline> holes = {}) {
            const Placement2d at = placement2d(ref_arg(*in, 2));
            if (!at.flat)
                return std::shared_ptr<FaceSurfaceN>();
            if (at.stated) {
                outer.place(at.c, at.s, at.o, at.mirrored);
                for (ArcOutline &h : holes)
                    h.place(at.c, at.s, at.o, at.mirrored);
            }
            return profile_of(std::move(outer), std::move(holes));
        };
        auto box = [&](double hx, double hy, double r) {
            return rounded({{{-hx, -hy, 0}, r}, {{hx, -hy, 0}, r}, {{hx, hy, 0}, r}, {{-hx, hy, 0}, r}});
        };
        // How much a face with this slope, an angle, rises over a length of 1. Not a number from a right angle on,
        // where the tangent begins again: no check on what comes of it passes.
        auto slope = [&](size_t i) {
            const double a = ad(in, i) * plane_angle_scale();
            return a == 0 ? 0.0 : std::abs(a) < PI / 2 ? std::tan(a) : std::numeric_limits<double>::quiet_NaN();
        };
        // Whether y, at an end of the inner face of a flange, leaves the flange a thickness and is on its side of the
        // middle.
        auto in_half = [](double y, double hy) { return y > 0 && y < hy; };

        if (is("IFCRECTANGLEPROFILEDEF") || is("IFCROUNDEDRECTANGLEPROFILEDEF")) { // (.., XDim, YDim[, RoundingRadius])
            const double hx = ad(in, 3) / 2, hy = ad(in, 4) / 2;
            if (hx <= 0 || hy <= 0)
                return nullptr;
            return placed(box(hx, hy, is("IFCRECTANGLEPROFILEDEF") ? 0.0 : ad(in, 5)));
        }
        if (is("IFCRECTANGLEHOLLOWPROFILEDEF")) {
            // (.., XDim, YDim, WallThickness, InnerFilletRadius, OuterFilletRadius)
            const double hx = ad(in, 3) / 2, hy = ad(in, 4) / 2, t = ad(in, 5);
            if (hx <= 0 || hy <= 0 || t <= 0 || t >= hx || t >= hy)
                return nullptr;
            return placed(box(hx, hy, ad(in, 7)), {box(hx - t, hy - t, ad(in, 6))});
        }
        if (is("IFCCIRCLEPROFILEDEF")) { // (.., Radius)
            const double r = ad(in, 3);
            return r > 0 ? placed(ArcOutline::circle({}, r)) : nullptr;
        }
        if (is("IFCCIRCLEHOLLOWPROFILEDEF")) { // (.., Radius, WallThickness)
            const double r = ad(in, 3), t = ad(in, 4);
            if (r <= 0 || t <= 0 || t >= r)
                return nullptr;
            return placed(ArcOutline::circle({}, r), {ArcOutline::circle({}, r - t)});
        }
        if (is("IFCISHAPEPROFILEDEF")) {
            // (.., OverallWidth, OverallDepth, WebThickness, FlangeThickness, FilletRadius, FlangeEdgeRadius,
            // FlangeSlope)
            const double bx = ad(in, 3) / 2, hy = ad(in, 4) / 2, wx = ad(in, 5) / 2, tf = ad(in, 6);
            if (bx <= 0 || hy <= 0 || wx <= 0 || tf <= 0)
                return nullptr;
            // The thickness of a tapered flange is the one at a quarter of the width, as for a T.
            const double k = slope(9);
            double tip = hy - tf + k * bx / 2, root = hy - tf - k * (bx / 2 - wx); // y of the flange's inner face
            if (k != 0 && !(in_half(tip, hy) && in_half(root, hy)))
                tip = root = too_steep(hy - tf);
            const double r = ad(in, 7), re = ad(in, 8);
            return placed(rounded({{{bx, -hy, 0}},
                                   {{bx, -tip, 0}, re},
                                   {{wx, -root, 0}, r},
                                   {{wx, root, 0}, r},
                                   {{bx, tip, 0}, re},
                                   {{bx, hy, 0}},
                                   {{-bx, hy, 0}},
                                   {{-bx, tip, 0}, re},
                                   {{-wx, root, 0}, r},
                                   {{-wx, -root, 0}, r},
                                   {{-bx, -tip, 0}, re},
                                   {{-bx, -hy, 0}}}));
        }
        if (is("IFCTSHAPEPROFILEDEF")) {
            // (.., Depth, FlangeWidth, WebThickness, FlangeThickness, FilletRadius, FlangeEdgeRadius, WebEdgeRadius,
            // WebSlope, FlangeSlope). Flange at +y, web hanging to -y.
            const double hy = ad(in, 3) / 2, fx = ad(in, 4) / 2, wx = ad(in, 5) / 2, tf = ad(in, 6);
            if (hy <= 0 || fx <= 0 || wx <= 0 || tf <= 0)
                return nullptr;
            // Tapered, the flange has its thickness at a quarter of the width, and the web its own at half the depth:
            // y = fy + kf (x - fx / 2) and x = wx + kw y, which meet in (rx, ry).
            const double kf = slope(11), kw = slope(10), fy = hy - tf;
            double tip = fy + kf * fx / 2, foot = wx - kw * hy;
            double ry = (fy + kf * (wx - fx / 2)) / (1 - kf * kw), rx = kw != 0 ? wx + kw * ry : wx;
            // At both its ends the flange has a thickness and is above the foot, and the web a width; the two faces
            // meet on the outside of the web and not, when both are steep, on the other side.
            if (!(tip < hy && tip > -hy && foot > 0 && rx > 0 && rx < fx && ry > -hy && ry < hy && kf * kw < 1)) {
                if (kf != 0 || kw != 0)
                    too_steep(0);
                tip = ry = fy;
                foot = rx = wx;
            }
            const double r = ad(in, 7), re = ad(in, 8), rw = ad(in, 9);
            return placed(rounded({{{foot, -hy, 0}, rw},
                                   {{rx, ry, 0}, r},
                                   {{fx, tip, 0}, re},
                                   {{fx, hy, 0}},
                                   {{-fx, hy, 0}},
                                   {{-fx, tip, 0}, re},
                                   {{-rx, ry, 0}, r},
                                   {{-foot, -hy, 0}, rw}}));
        }
        if (is("IFCUSHAPEPROFILEDEF")) {
            // (.., Depth, FlangeWidth, WebThickness, FlangeThickness, FilletRadius, EdgeRadius, FlangeSlope). Open to
            // +x.
            const double hy = ad(in, 3) / 2, w = ad(in, 4), tw = ad(in, 5), tf = ad(in, 6);
            if (hy <= 0 || w <= 0 || tw <= 0 || tf <= 0)
                return nullptr;
            const double x0 = -w / 2, x1 = w / 2, wx = -w / 2 + tw;
            const double k = slope(9); // tapered, the flange has its thickness at half its width
            double tip = hy - tf + k * x1, root = hy - tf + k * wx;
            if (k != 0 && !(in_half(tip, hy) && in_half(root, hy)))
                tip = root = too_steep(hy - tf);
            const double r = ad(in, 7), re = ad(in, 8);
            return placed(rounded({{{x0, -hy, 0}},
                                   {{x1, -hy, 0}},
                                   {{x1, -tip, 0}, re},
                                   {{wx, -root, 0}, r},
                                   {{wx, root, 0}, r},
                                   {{x1, tip, 0}, re},
                                   {{x1, hy, 0}},
                                   {{x0, hy, 0}}}));
        }
        if (is("IFCDERIVEDPROFILEDEF")) {
            // (ProfileType, Name, ParentProfile, Operator=IfcCartesianTransformationOperator2D, Label)
            const adacpp::step::RecordPath::Step on(path_, pid);
            if (!on) {
                lose_circular(pid);
                return nullptr;
            }
            const long op = ref_arg(*in, 3);
            if (depth >= limits::MAX_NESTING) {
                lose_over(pid, "profiles nested too deeply");
                return nullptr;
            }
            auto base = profile_face(ref_arg(*in, 2), depth + 1);
            if (!base || base->bounds.empty())
                return nullptr;
            const Mat4 m = op_matrix(op);
            if (flattens(narrow(m))) {
                lose(op, "a profile flattened by its operator");
                return nullptr;
            }
            solid_transform::map_loops(*base, {m[0], m[1], 0}, {m[4], m[5], 0}, {m[12], m[13], 0});
            return base;
        }
        const bool voids = is("IFCARBITRARYPROFILEDEFWITHVOIDS");
        if (voids || is("IFCARBITRARYCLOSEDPROFILEDEF")) { // (ProfileType, ProfileName, OuterCurve[, InnerCurves])
            std::vector<long> inner;
            if (voids && in->args.size() > 3 && in->args[3].is_list())
                for (const Value &cr : in->args[3].items)
                    if (cr.is_ref())
                        inner.push_back(cr.i);
            // The holes count together with the outline: one that is named again is there again.
            outline_pieces_.clear();
            size_t pieces = 0;
            const size_t limits_told = over_calls_;
            const long outline = ref_arg(*in, 2);
            ArcOutline outer = closed_curve2d(outline, pid, pieces);
            std::vector<ArcOutline> holes;
            for (const long id : inner) {
                const size_t told = loss_.calls;
                ArcOutline h = closed_curve2d(id, pid, pieces);
                if (over_calls_ != limits_told)
                    return nullptr;
                if (h.bounds())
                    holes.push_back(std::move(h));
                else
                    lose_unless(told, id);
            }
            return profile_of(std::move(outer), std::move(holes));
        }
        lose_unreadable(pid);
        return nullptr;
    }
    double too_steep(double without) {
        misfit_ = "slope-too-steep";
        return without;
    }
    // Wrap a 2D outer polygon + optional hole polygons (z=0) as a planar profile FaceSurfaceN. Holes are
    // reversed (opposite winding) so the cap triangulates the void and the swept side bands face right.
    static std::shared_ptr<FaceSurfaceN> make_profile(std::vector<Vec3> outer,
                                                      std::vector<std::vector<Vec3>> holes = {}) {
        if (outer.size() < 3)
            return nullptr;
        auto prof = std::make_shared<FaceSurfaceN>();
        prof->surface = std::make_shared<PlaneSurface>(Frame{});
        prof->same_sense = true;
        auto add = [&](std::vector<Vec3> poly) {
            auto lp = std::make_shared<LoopN>();
            lp->is_poly = true;
            lp->polygon = std::move(poly);
            FaceBoundN fb;
            fb.loop = lp;
            fb.orientation = true;
            prof->bounds.push_back(fb);
        };
        add(std::move(outer));
        for (auto &h : holes)
            if (h.size() >= 3) {
                std::reverse(h.begin(), h.end());
                add(std::move(h));
            }
        return prof;
    }
    static std::shared_ptr<FaceSurfaceN> make_poly_profile(std::vector<Vec3> poly) {
        return make_profile(std::move(poly));
    }
    static std::vector<Vec3> circle_poly(double r, int n = 0) {
        // Segment count from a ~17deg chord angle — consistent with the tessellator's angular default
        // (max_angle ~0.30-0.35 rad), so a swept disk / round profile isn't discretized FINER than
        // every other surface. A fixed 64-gon made rebar swept-disks ~3x denser than the OCC/Python
        // output (13948 vs ~3900 tris/bar). Clamp [12,64]. Callers can still force an explicit n.
        if (n <= 0)
            n = std::max(12, std::min(64, (int) std::ceil(TWO_PI / 0.30)));
        std::vector<Vec3> p;
        p.reserve(n);
        for (int i = 0; i < n; ++i) {
            double a = 2.0 * PI * i / n;
            p.push_back({r * std::cos(a), r * std::sin(a), 0});
        }
        return p;
    }
    // On through `m` to `b` along the circle through `a` and both, or by straight sides if the three are on one line.
    static void arc_through(ArcOutline &out, const Vec3 &a, const Vec3 &m, const Vec3 &b) {
        const Vec3 u = m - a, v = b - a;
        const double turn = u.cross(v).z, wide = std::max({u.norm(), v.norm(), (b - m).norm()});
        if (!(std::abs(turn) > 1e-9 * wide * wide)) {
            for (const Vec3 &p : {a, m, b})
                out.line_to(p);
            return;
        }
        const double uu = u.dot(u), vv = v.dot(v);
        const Vec3 to_centre = Vec3{v.y * uu - u.y * vv, u.x * vv - v.x * uu, 0} * (0.5 / turn);
        out.arc_to(a + to_centre, to_centre.norm(), turn > 0, a, b);
    }
    // An outline's curve: IfcPolyline, IfcIndexedPolyCurve, IfcCompositeCurve and IfcTrimmedCurve of these, IfcLine and
    // IfcCircle, or a whole IfcCircle. It is one of those of the profile `pid`, which has `pieces` of them so far; none
    // if they are too many, which is recorded.
    ArcOutline closed_curve2d(long cid, long pid, size_t &pieces) {
        const size_t limits_told = over_calls_;
        ArcOutline o;
        if (!outline_pieces_.too_many(pieces, cid)) // for one named again, before it is read again
            o = *outline_pieces_.part(
                cid, [&] { return curve2d(cid); },
                [](const ArcOutline &read) { return std::max<size_t>(read.points.size(), 1); });
        pieces += outline_pieces_.pieces(cid);
        if (outline_pieces_.too_many(pieces)) {
            if (over_calls_ == limits_told) // else the curve has said so
                lose_repeated(pid, "an outline");
            return {};
        }
        o.close();
        return o;
    }
    // The curve from its start to its end, in the plane of x and y.
    ArcOutline curve2d(long cid, int depth = 0) {
        ArcOutline out;
        const Instance *in = inst(cid);
        if (!in)
            return out;
        if (iequals(in->type, "IFCPOLYLINE")) {
            if (!in->args.empty() && in->args[0].is_list())
                for (const Value &pr : in->args[0].items)
                    if (pr.is_ref()) {
                        Vec3 p = point(pr.i);
                        out.line_to({p.x, p.y, 0});
                    }
        } else if (iequals(in->type, "IFCINDEXEDPOLYCURVE")) {
            const Instance *pl = inst(ref_arg(*in, 0)); // IfcCartesianPointList2D(CoordList)
            std::vector<Vec3> coords{{0, 0, 0}};        // 1-based: coords[0] is a placeholder
            if (pl && !pl->args.empty() && pl->args[0].is_list())
                for (const Value &row : pl->args[0].items)
                    if (row.is_list() && row.items.size() >= 2)
                        coords.push_back({row.items[0].as_double(), row.items[1].as_double(), 0});
            auto at = [&](long i1) -> Vec3 {
                return (i1 >= 1 && (size_t) i1 < coords.size()) ? coords[i1] : Vec3{0, 0, 0};
            };
            // Segments (arg 1): a list of typed [Keyword, ((indices))] pairs. IfcLineIndex is a
            // polyline through ALL its points; IfcArcIndex is a circular arc through three.
            // Absent Segments -> the raw coord polygon.
            const Value *segs = (in->args.size() > 1 && in->args[1].is_list()) ? &in->args[1] : nullptr;
            if (segs && !segs->items.empty()) {
                for (size_t k = 0; k + 1 < segs->items.size(); k += 2) {
                    const Value &kw = segs->items[k];
                    const Value &al = segs->items[k + 1];
                    if (kw.kind != adacpp::step::Kind::Keyword || !al.is_list() || al.items.empty() ||
                        !al.items[0].is_list())
                        continue;
                    const std::vector<Value> &ix = al.items[0].items;
                    if (iequals(kw.s, "IFCARCINDEX") && ix.size() == 3) {
                        arc_through(out, at(ix[0].i), at(ix[1].i), at(ix[2].i));
                    } else {
                        for (const Value &iv : ix)
                            out.line_to(at(iv.kind == adacpp::step::Kind::Int ? iv.i : (long) iv.as_double()));
                    }
                }
            } else {
                for (size_t i = 1; i < coords.size(); ++i)
                    out.line_to(coords[i]);
            }
        } else if (iequals(in->type, "IFCCOMPOSITECURVE") && depth < 16) {
            // (Segments=list of IfcCompositeCurveSegment, SelfIntersect). Each segment is
            // (Transition, SameSense, ParentCurve), run through backwards if SameSense=.F.
            const adacpp::step::RecordPath::Step on(path_, cid);
            if (!on) {
                lose_circular(cid);
                return out;
            }
            size_t pieces = 0;
            if (!in->args.empty() && in->args[0].is_list())
                for (const Value &sref : in->args[0].items) {
                    if (!sref.is_ref())
                        continue;
                    const Instance *seg = inst(sref.i);
                    if (!seg || seg->args.size() < 3 || !seg->args[2].is_ref()) {
                        lose_unreadable(sref.i);
                        continue;
                    }
                    bool same = !(seg->args[1].kind == adacpp::step::Kind::Enum && seg->args[1].s == "F");
                    const long of = seg->args[2].i;
                    std::shared_ptr<const ArcOutline> part;
                    if (!outline_pieces_.too_many(pieces, of)) // for one named again, before it is read again
                        part = outline_pieces_.part(
                            of, [&] { return curve2d(of, depth + 1); },
                            [](const ArcOutline &o) { return o.points.size(); });
                    pieces += outline_pieces_.pieces(of);
                    if (outline_pieces_.too_many(pieces)) {
                        lose_repeated(cid, "an outline");
                        return {};
                    }
                    if (same) {
                        out.append(*part);
                    } else {
                        ArcOutline back = *part;
                        back.reverse();
                        out.append(back);
                    }
                }
            outline_pieces_.consists_of(cid, pieces);
        } else if (iequals(in->type, "IFCTRIMMEDCURVE")) {
            trimmed_curve2d(*in, out);
        } else if (iequals(in->type, "IFCCIRCLE") && ad(in, 1) > 0) {
            const Placement2d at = placement2d(ref_arg(*in, 0));
            if (!at.flat)
                return out;
            const double r = ad(in, 1);
            const Vec3 start = at.o + Vec3{at.c * r, at.s * r, 0};
            out.arc_to(at.o, r, !at.mirrored, start, start);
        } else {
            lose_unreadable(cid); // a whole outline, or the stretch of one that a segment covers
        }
        return out;
    }
    // An IfcTrimmedCurve (BasisCurve, Trim1, Trim2, SenseAgreement, MasterRepresentation) in the plane of x and y, on
    // an IfcLine or an IfcCircle. A trim is a parameter (on a circle an angle in the model's unit), a point, or both:
    // then a line goes by the point, and a circle by the parameter unless MasterRepresentation prefers the point.
    // SenseAgreement=.F. runs from Trim1 to Trim2 against the basis curve.
    void trimmed_curve2d(const Instance &in, ArcOutline &out) {
        const Instance *basis = inst(ref_arg(in, 0));
        if (!basis) {
            lose_unreadable(ref_arg(in, 0));
            return;
        }
        bool sense = !(in.args.size() > 3 && in.args[3].kind == adacpp::step::Kind::Enum && in.args[3].s == "F");
        // Trim1/Trim2 are SETs of IfcTrimmingSelect: an IfcParameterValue ([Keyword, List[Real]] or a
        // bare number) and/or an IfcCartesianPoint ref.
        auto read_trim = [&](const Value &set, double &param, bool &has_p, Vec3 &cart, bool &has_c) {
            has_p = has_c = false;
            if (!set.is_list())
                return;
            for (const Value &e : set.items) {
                if (numeric(e)) {
                    param = e.as_double();
                    has_p = true;
                } else if (e.is_list() && !e.items.empty() && numeric(e.items[0])) {
                    param = e.items[0].as_double();
                    has_p = true;
                } else if (e.is_ref()) {
                    const Instance *cp = inst(e.i);
                    if (cp && iequals(cp->type, "IFCCARTESIANPOINT")) {
                        cart = point(e.i);
                        has_c = true;
                    }
                }
            }
        };
        double t1 = 0, t2 = 0;
        bool hp1 = false, hp2 = false, hc1 = false, hc2 = false;
        Vec3 c1{}, c2{};
        if (in.args.size() > 1)
            read_trim(in.args[1], t1, hp1, c1, hc1);
        if (in.args.size() > 2)
            read_trim(in.args[2], t2, hp2, c2, hc2);
        if (iequals(basis->type, "IFCLINE")) {
            // IfcLine(Pnt, Dir=IfcVector(Orientation, Magnitude)); P(u) = Pnt + u*Magnitude*Orientation.
            Vec3 p0 = point(ref_arg(*basis, 0));
            const Instance *vec = inst(ref_arg(*basis, 1));
            Vec3 od = vec ? dir(ref_arg(*vec, 0)) : Vec3{1, 0, 0};
            double mag = (vec && vec->args.size() > 1 && numeric(vec->args[1])) ? vec->args[1].as_double() : 1.0;
            auto at = [&](double u, bool hc, const Vec3 &cp) -> Vec3 {
                return hc ? cp : Vec3{p0.x + u * mag * od.x, p0.y + u * mag * od.y, 0};
            };
            Vec3 a = at(t1, hc1, c1), b = at(t2, hc2, c2);
            if (!sense)
                std::swap(a, b);
            out.line_to(a);
            out.line_to(b);
        } else if (iequals(basis->type, "IFCCIRCLE") && ad(basis, 1) > 0) {
            const double r = ad(basis, 1), sc = plane_angle_scale();
            const Placement2d pos = placement2d(ref_arg(*basis, 0));
            if (!pos.flat)
                return;
            const double hand = pos.mirrored ? -1 : 1;
            const bool by_point =
                in.args.size() > 4 && in.args[4].kind == adacpp::step::Kind::Enum && in.args[4].s == "CARTESIAN";
            auto angle = [&](double t, bool hp, bool hc, const Vec3 &p) { // from the placement's x axis
                if (hc && (by_point || !hp)) {
                    const Vec3 d = p - pos.o;
                    return std::atan2(hand * (pos.c * d.y - pos.s * d.x), pos.c * d.x + pos.s * d.y);
                }
                return t * sc;
            };
            const double a1 = angle(t1, hp1, hc1, c1), a2 = angle(t2, hp2, hc2, c2);
            auto at = [&](double a) {
                const double x = r * std::cos(a), y = hand * r * std::sin(a);
                return Vec3{pos.o.x + pos.c * x - pos.s * y, pos.o.y + pos.s * x + pos.c * y, 0};
            };
            const double way = wrap_2pi(a2 - a1); // equal ends: all the way round
            const Vec3 start = at(a1);
            out.arc_to(pos.o, r, sense != pos.mirrored, start, way < 1e-9 || way > TWO_PI - 1e-9 ? start : at(a2));
        } else {
            lose_unreadable(ref_arg(in, 0));
        }
    }
    struct Placement2d {
        Vec3 o{0, 0, 0};
        double c = 1, s = 0; // of the angle from x to its own x
        bool stated = false;
        bool mirrored = false; // its y is on the right of its x
        bool flat = true;      // false: it isn't in the plane of x and y, which is noted as a loss
    };
    // An IfcAxis2Placement2D (Location, RefDirection); $ is the origin. An IfcAxis2Placement3D has its Axis between
    // them: with one along -z its y runs the other way.
    Placement2d placement2d(long pid) {
        Placement2d at;
        const Instance *in = inst(pid);
        if (!in)
            return at;
        at.stated = true;
        const bool spatial = iequals(in->type, "IFCAXIS2PLACEMENT3D");
        const size_t ref = spatial ? 2 : 1;
        if (spatial && in->args.size() > 1 && in->args[1].is_ref()) {
            const Vec3 z = dir(in->args[1].i);
            if (std::hypot(z.x, z.y) > ifc_transform::TOLERANCE * z.norm()) {
                lose(pid, "a placement in a profile that leans out of its plane");
                at.flat = false;
                return at;
            }
            at.mirrored = z.z < 0;
        }
        if (!in->args.empty() && in->args[0].is_ref()) {
            const Vec3 p = point(in->args[0].i);
            at.o = {p.x, p.y, 0};
        }
        if (in->args.size() > ref && in->args[ref].is_ref()) {
            Vec3 rd = dir(in->args[ref].i);
            double n = std::hypot(rd.x, rd.y);
            if (n > 1e-12) {
                at.c = rd.x / n;
                at.s = rd.y / n;
            }
        }
        return at;
    }
    // One procedural solid per root. False (+ flags mixed_) if a brep or a DIFFERENT solid is already
    // present; mapped instances of the same solid (same id) are allowed (their transforms accumulate).
    bool claim_solid(NgeomRoot &root, long id) {
        if (!root.faces.empty()) {
            mixed_ = true;
            return false;
        }
        if ((root.extrusion || root.revolve || root.boolean || root.sweep) && solid_src_ != id) {
            mixed_ = true;
            return false;
        }
        solid_src_ = id;
        return true;
    }
    static bool solid_ok(const SolidItemN &it) {
        return it.extrusion || it.revolve || it.boolean || it.sweep || !it.faces.empty();
    }
    // Resolve an IfcSolidModel / IfcCsgPrimitive3D / IfcBooleanResult / IfcHalfSpaceSolid into a
    // SolidItemN (the boolean-operand form).
    // A chain of cuts is read with a list of what is open instead of a call for each: a plate with a thousand openings
    // is a thousand levels deep, which is more than the stack of some threads holds.
    SolidItemN resolve_solid_item(long id) {
        struct Box {
            bool known = false, found = false;
            Vec3 min, max;
        };
        struct Open {
            Open(adacpp::step::RecordPath &path, long id) : id(id), on(path, id) {}
            long id;
            adacpp::step::RecordPath::Step on;
            std::shared_ptr<BooleanN> boolean; // null for an IfcCsgSolid, which is what it names
            long first = 0, second = 0;
            bool has_first = false;
            size_t told = 0;
            Box box; // of the first operand
        };
        std::forward_list<Open> open;
        // What each boolean came to, null if to nothing, and its box. One that is named again is the same solid, as the
        // box that bounds it counts for half-spaces alone: where each names the next one twice, reading it anew would
        // take twice the time for every level.
        std::unordered_map<long, std::pair<std::shared_ptr<BooleanN>, Box>> known;
        Box bounds, box; // what bounds a half-space as the next record; that of `item`
        for (;;) {
            SolidItemN item;
            box.known = false;
            const auto again = known.find(id);
            if (again != known.end()) {
                item.boolean = again->second.first;
                box = again->second.second;
                loss_.calls += item.boolean == nullptr; // the reason is told
            } else if (open.emplace_front(path_, id); !open.front().on) {
                open.pop_front();
                lose_circular(id);
            } else {
                Open &now = open.front();
                const Instance *in = inst(id);
                if (in && iequals(in->type, "IFCCSGSOLID")) {
                    id = ref_arg(*in, 0);
                    continue;
                }
                if (in && in->args.size() >= 3 &&
                    (iequals(in->type, "IFCBOOLEANRESULT") || iequals(in->type, "IFCBOOLEANCLIPPINGRESULT"))) {
                    // (Operator, FirstOperand, SecondOperand). op: 0 difference / 1 union / 2 intersection.
                    const std::string_view op =
                        (in->args[0].kind == adacpp::step::Kind::Enum) ? in->args[0].s : std::string_view("DIFFERENCE");
                    now.boolean = std::make_shared<BooleanN>();
                    boolean_ = true;
                    now.boolean->op = (op == "UNION") ? 1 : (op == "INTERSECTION") ? 2 : 0;
                    now.first = ref_arg(*in, 1);
                    now.second = ref_arg(*in, 2);
                    now.told = loss_.calls;
                    bounds = {};
                    id = now.first;
                    continue;
                }
                item = solid_item_of(id, bounds.found ? &bounds.min : nullptr, bounds.found ? &bounds.max : nullptr);
                // Without the part that a circle is in, a hole or a stretch of its path, it would be another solid.
                if (path_.circular(id))
                    item = {};
                open.pop_front();
            }
            bool next = false;
            while (!open.empty() && !next) {
                Open &now = open.front();
                if (now.boolean) {
                    SolidItemN &operand = now.has_first ? now.boolean->b : now.boolean->a;
                    operand = std::move(item);
                    item = {};
                    const bool ok = solid_ok(operand);
                    if (!ok) {
                        lose_unless(now.told, now.has_first ? now.second : now.first);
                    } else if (!now.has_first) { // which bounds a half-space as the second
                        now.box = box.known ? box : Box{true};
                        if (!box.known)
                            now.box.found = solid_item_bbox(operand, now.box.min, now.box.max);
                        now.has_first = true;
                        now.told = loss_.calls;
                        bounds = now.box;
                        id = now.second;
                        next = true;
                        continue;
                    } else {
                        item.boolean = std::move(now.boolean);
                        box = now.box; // the result lies in its first operand's
                    }
                }
                if (path_.circular(now.id))
                    item = {};
                if (now.first)
                    known.emplace(now.id, std::pair(item.boolean, box));
                open.pop_front();
            }
            if (!next)
                return item;
        }
    }
    // One that is no boolean and no IfcCsgSolid. `ref*`: the box that bounds a half-space, that of the operand it cuts.
    SolidItemN solid_item_of(long id, const Vec3 *refmin, const Vec3 *refmax) {
        SolidItemN out;
        const Instance *in = inst(id);
        if (!in)
            return out;
        std::string_view t = in->type;
        if (iequals(t, "IFCEXTRUDEDAREASOLID")) {
            auto prof = profile_face(ref_arg(*in, 0));
            if (!prof)
                return out;
            auto ex = std::make_shared<ExtrusionN>();
            ex->profile = prof;
            ex->frame = (in->args.size() > 1 && in->args[1].is_ref()) ? axis2(in->args[1].i) : Frame{};
            if (in->args.size() > 2 && in->args[2].is_ref())
                ex->direction = pointing_along(dir(in->args[2].i));
            ex->depth = in->args.size() > 3 ? in->args[3].as_double() : 0.0;
            out.extrusion = ex;
        } else if (iequals(t, "IFCREVOLVEDAREASOLID")) {
            auto prof = profile_face(ref_arg(*in, 0));
            if (!prof)
                return out;
            auto rv = std::make_shared<RevolveN>();
            rv->profile = prof;
            rv->frame = (in->args.size() > 1 && in->args[1].is_ref()) ? axis2(in->args[1].i) : Frame{};
            const Instance *ax = inst(ref_arg(*in, 2));
            rv->axis_origin =
                (ax && ax->args.size() > 0 && ax->args[0].is_ref()) ? point(ax->args[0].i) : Vec3{0, 0, 0};
            rv->axis_dir = (ax && ax->args.size() > 1 && ax->args[1].is_ref()) ? dir(ax->args[1].i) : Vec3{0, 0, 1};
            rv->angle = in->args.size() > 3 ? in->args[3].as_double() : 0.0;
            out.revolve = rv;
        } else if (iequals(t, "IFCBLOCK")) {
            double X = ad(in, 1), Y = ad(in, 2), Z = ad(in, 3);
            if (X <= 0 || Y <= 0 || Z <= 0)
                return out;
            auto ex = std::make_shared<ExtrusionN>();
            ex->profile = make_poly_profile({{0, 0, 0}, {X, 0, 0}, {X, Y, 0}, {0, Y, 0}});
            ex->frame = axis2(ref_arg(*in, 0));
            ex->direction = {0, 0, 1};
            ex->depth = Z;
            out.extrusion = ex->profile ? ex : nullptr;
        } else if (iequals(t, "IFCRIGHTCIRCULARCYLINDER")) {
            double H = ad(in, 1), R = ad(in, 2);
            if (H <= 0 || R <= 0)
                return out;
            auto ex = std::make_shared<ExtrusionN>();
            ex->profile = profile_of(ArcOutline::circle({}, R));
            ex->frame = axis2(ref_arg(*in, 0));
            ex->direction = {0, 0, 1};
            ex->depth = H;
            out.extrusion = ex->profile ? ex : nullptr;
        } else if (iequals(t, "IFCSPHERE")) {
            double R = ad(in, 1);
            if (R <= 0)
                return out;
            std::vector<Vec3> poly;
            const int n = 32;
            for (int i = 0; i <= n; ++i) {
                double a = -PI / 2 + PI * i / n;
                poly.push_back({R * std::cos(a), R * std::sin(a), 0});
            }
            auto rv = std::make_shared<RevolveN>();
            rv->profile = make_poly_profile(std::move(poly));
            rv->frame = axis2(ref_arg(*in, 0));
            rv->axis_origin = {0, 0, 0};
            rv->axis_dir = {0, 1, 0};
            rv->angle = 2.0 * PI;
            out.revolve = rv->profile ? rv : nullptr;
        } else if (iequals(t, "IFCRIGHTCIRCULARCONE")) {
            double H = ad(in, 1), R = ad(in, 2);
            if (H <= 0 || R <= 0)
                return out;
            auto rv = std::make_shared<RevolveN>();
            rv->profile = make_poly_profile({{0, 0, 0}, {R, 0, 0}, {0, H, 0}});
            Frame pos = axis2(ref_arg(*in, 0));
            Frame F;
            F.o = pos.o;
            F.x = pos.x;
            F.y = pos.z;
            F.z = pos.x.cross(pos.z);
            rv->frame = F;
            rv->axis_origin = {0, 0, 0};
            rv->axis_dir = {0, 1, 0};
            rv->angle = 2.0 * PI;
            out.revolve = rv->profile ? rv : nullptr;
        } else if (iequals(t, "IFCADVANCEDBREP") || iequals(t, "IFCFACETEDBREP")) {
            add_shell_faces(ref_arg(*in, 0), out, true); // shell (arg 0) — bounded face loop, same as shells below
        } else if (iequals(t, "IFCHALFSPACESOLID")) {
            if (auto ex = mk_halfspace(in, refmin, refmax))
                out.extrusion = ex;
        } else if (iequals(t, "IFCPOLYGONALFACESET")) {
            // (Coordinates=IfcCartesianPointList3D, Closed, Faces=IfcIndexedPolygonalFace[], PnIndex)
            const bool closed = is_true(*in, 1);
            std::vector<Vec3> pts = point_list_3d(ref_arg(*in, 0)); // own copy — survives a cache_ clear
            std::vector<long> face_ids;
            if (in->args.size() > 2 && in->args[2].is_list())
                for (const Value &fref : in->args[2].items) // copy first — the loop below may clear cache_
                    if (fref.is_ref())
                        face_ids.push_back(fref.i);
            iter_faces_bounded(face_ids, [&](long fid) {
                const Instance *pf = inst(fid); // IfcIndexedPolygonalFace(CoordIndex[, Inner])
                if (!pf || pf->args.empty() || !pf->args[0].is_list()) {
                    lose_unreadable(fid);
                    return;
                }
                if (pf->args.size() > 1 && pf->args[1].is_list() && !pf->args[1].items.empty())
                    lose(fid, "the holes of a polygonal face");
                std::vector<Vec3> poly;
                bool whole = true;
                for (const Value &iv : pf->args[0].items)
                    whole &= push_pt(poly, pts, iv);
                if (!whole || poly.size() < 3)
                    lose(fid, "a corner of a polygonal face");
                if (!take_corners(fid, poly.size()))
                    return;
                if (auto f = make_profile(poly)) {
                    set_plane_from_loop(*f);
                    out.faces.push_back(f);
                }
            });
            add_shell(out, 0, Kind::Sheet, closed ? Called::Closed : Called::Neither);
        } else if (iequals(t, "IFCTRIANGULATEDFACESET")) {
            // (Coordinates, Normals, Closed, CoordIndex=list of (i,j,k) triples, PnIndex)
            std::vector<Vec3> pts = point_list_3d(ref_arg(*in, 0));
            if (in->args.size() > 3 && in->args[3].is_list())
                for (const Value &tri : in->args[3].items)
                    if (tri.is_list() && tri.items.size() >= 3) {
                        std::vector<Vec3> poly;
                        bool whole = true;
                        for (const Value &iv : tri.items)
                            whole &= push_pt(poly, pts, iv);
                        if (!whole)
                            lose(id, "a corner of a triangle");
                        if (poly.size() >= 3)
                            if (auto f = make_profile(poly)) {
                                set_plane_from_loop(*f);
                                out.faces.push_back(f);
                            }
                    }
            add_shell(out, 0, Kind::Sheet, is_true(*in, 2) ? Called::Closed : Called::Neither);
        } else if (iequals(t, "IFCSHELLBASEDSURFACEMODEL")) { // (SbsmBoundary = shells)
            if (!in->args.empty() && in->args[0].is_list())
                for (const Value &sh : in->args[0].items)
                    if (sh.is_ref())
                        add_shell_faces(sh.i, out);
        } else if (iequals(t, "IFCFACEBASEDSURFACEMODEL")) { // (FbsmFaces = IfcConnectedFaceSet[])
            if (!in->args.empty() && in->args[0].is_list())
                for (const Value &cfs : in->args[0].items)
                    if (cfs.is_ref())
                        add_shell_faces(cfs.i, out);
        } else if (iequals(t, "IFCCONNECTEDFACESET") || iequals(t, "IFCOPENSHELL") || iequals(t, "IFCCLOSEDSHELL")) {
            add_shell_faces(id, out);
        } else if (iequals(t, "IFCADVANCEDFACE") || iequals(t, "IFCFACESURFACE") || iequals(t, "IFCFACE")) {
            if (auto f = face(id)) // a bare face as the representation item
                out.faces.push_back(f);
            add_shell(out, 0, Kind::Sheet, Called::Neither);
        } else if (iequals(t, "IFCSWEPTDISKSOLID")) {
            // (Directrix, Radius, InnerRadius, StartParam, EndParam) — a disk/annulus swept along the
            // 3D directrix (rebar, pipes). Trim params ignored (full directrix).
            std::vector<Vec3> dp = directrix_points(ref_arg(*in, 0));
            double radius = ad(in, 1);
            double inner = (in->args.size() > 2 && (in->args[2].kind == adacpp::step::Kind::Real ||
                                                    in->args[2].kind == adacpp::step::Kind::Int))
                               ? in->args[2].as_double()
                               : 0.0;
            out.sweep = mk_swept_disk(dp, radius, inner);
        } else if (iequals(t, "IFCFIXEDREFERENCESWEPTAREASOLID")) {
            // (SweptArea, Position, Directrix, StartParam, EndParam, FixedReference)
            auto prof = profile_face(ref_arg(*in, 0));
            Frame pos = axis2(ref_arg(*in, 1));
            std::vector<Vec3> dp = directrix_points(ref_arg(*in, 2));
            Vec3 fref = (in->args.size() > 5 && in->args[5].is_ref()) ? dir(in->args[5].i) : Vec3{0, 0, 1};
            out.sweep = mk_fixed_ref_swept(prof, dp, pos, fref);
        } else if (iequals(t, "IFCSECTIONEDSOLIDHORIZONTAL")) {
            // (Directrix, CrossSections, CrossSectionPositions, FixedAxisVertical). Uniform sections
            // (all CrossSections identical) sweep like a fixed-vertical-reference solid; varying
            // sections aren't a single SweepN -> skipped.
            std::vector<Vec3> dp = directrix_points(ref_arg(*in, 0));
            long sec0 = -1;
            bool uniform = true;
            if (in->args.size() > 1 && in->args[1].is_list())
                for (const Value &s : in->args[1].items)
                    if (s.is_ref()) {
                        if (sec0 < 0)
                            sec0 = s.i;
                        else if (s.i != sec0)
                            uniform = false;
                    }
            if (uniform && sec0 >= 0)
                out.sweep = mk_fixed_ref_swept(profile_face(sec0), dp, Frame{}, Vec3{0, 0, 1});
        }
        return out;
    }
    // Fixed-reference sweep: the profile's local-x tracks a FIXED reference direction (projected
    // perpendicular to the tangent), not a rotation-minimising frame. Used by
    // IfcFixedReferenceSweptAreaSolid + (with a vertical reference) IfcSectionedSolidHorizontal.
    std::shared_ptr<SweepN> mk_fixed_ref_swept(std::shared_ptr<FaceSurfaceN> profile, const std::vector<Vec3> &pts,
                                               const Frame &pos, Vec3 fref) {
        if (!profile || pts.size() < 2)
            return nullptr;
        int n = (int) pts.size();
        Vec3 fr = fref.norm() > 1e-9 ? fref.normalized() : Vec3{0, 0, 1};
        auto sw = std::make_shared<SweepN>();
        sw->frame = pos;
        sw->profile = profile;
        sw->origin.resize(n);
        sw->dir_x.resize(n);
        sw->dir_y.resize(n);
        for (int i = 0; i < n; ++i) {
            Vec3 tv = (i == 0) ? pts[1] - pts[0] : (i == n - 1) ? pts[n - 1] - pts[n - 2] : pts[i + 1] - pts[i - 1];
            Vec3 t = tv.norm() > 1e-12 ? tv.normalized() : Vec3{1, 0, 0};
            Vec3 dx = fr - t * t.dot(fr);
            if (dx.norm() < 1e-9) { // reference parallel to the tangent — any perpendicular will do
                Vec3 up = std::abs(t.z) < 0.9 ? Vec3{0, 0, 1} : Vec3{1, 0, 0};
                dx = up - t * t.dot(up);
            }
            dx = dx.normalized();
            sw->origin[i] = pts[i];
            sw->dir_x[i] = dx;
            sw->dir_y[i] = t.cross(dx);
        }
        // The radii of a disk are noted beside its circles, as those of an IfcSweptDiskSolid are (mk_swept_disk).
        if (const auto disk = brep_emit::swept_disk(*sw, 0.0, 0.3, false)) {
            sw->disk_radius = disk->radius;
            sw->disk_inner = disk->inner;
        }
        return sw;
    }

    // ---- IFC alignment curve sampling (port of adapy ngeom._alignment_sweep) ----------------------
    // Normalised Fresnel S(t)=∫sin(πu²/2), C(t)=∫cos(πu²/2) via power series (clothoid transitions).
    static void alignment_fresnel(double t, double &S, double &C) {
        double hp = PI / 2.0, t4 = t * t * t * t;
        C = 0.0;
        double term = t;
        for (int n = 0; n < 200; ++n) {
            double c = term / (4 * n + 1);
            C += c;
            if (std::abs(c) < 1e-18 && n > 2)
                break;
            term *= -(hp * hp) * t4 / ((2 * n + 1) * (2 * n + 2));
        }
        S = 0.0;
        term = hp * t * t * t;
        for (int n = 0; n < 200; ++n) {
            double s = term / (4 * n + 3);
            S += s;
            if (std::abs(s) < 1e-18 && n > 2)
                break;
            term *= -(hp * hp) * t4 / ((2 * n + 2) * (2 * n + 3));
        }
    }
    static bool numeric(const Value &v) {
        return v.kind == adacpp::step::Kind::Real || v.kind == adacpp::step::Kind::Int;
    }
    // Parent curve at arc length p (its own 2D frame) -> (point2d, unit tangent2d), as z=0 Vec3.
    bool alignment_parent_eval(long cid, double p, double seg_len, Vec3 &P, Vec3 &T) {
        const Instance *in = inst(cid);
        if (!in)
            return false;
        std::string_view t = in->type;
        if (iequals(t, "IFCLINE")) {
            P = {p, 0, 0};
            T = {1, 0, 0};
            return true;
        }
        if (iequals(t, "IFCCIRCLE")) {
            double r = ad(in, 1);
            if (std::abs(r) < 1e-12)
                return false;
            double th = p / r;
            P = {r * std::cos(th), r * std::sin(th), 0};
            T = {-std::sin(th), std::cos(th), 0};
            return true;
        }
        if (iequals(t, "IFCCLOTHOID")) {
            double A = ad(in, 1), scale = std::abs(A) * std::sqrt(PI);
            if (scale < 1e-12) {
                P = {p, 0, 0};
                T = {1, 0, 0};
                return true;
            }
            double tt = p / scale, S, C;
            alignment_fresnel(tt, S, C);
            double sgn = A < 0 ? -1.0 : 1.0, ph = PI * tt * tt / 2.0;
            P = {scale * C, sgn * scale * S, 0};
            T = Vec3{std::cos(ph), sgn * std::sin(ph), 0}.normalized();
            return true;
        }
        if (iequals(t, "IFCCOSINESPIRAL")) {
            double A1 = ad(in, 1);
            double A0 = (in->args.size() > 2 && numeric(in->args[2])) ? in->args[2].as_double() : 0.0;
            double L = std::abs(seg_len);
            auto theta = [&](double s) {
                double th = (A0 != 0.0) ? s / A0 : 0.0;
                if (L > 0.0 && A1 != 0.0)
                    th += (L / (PI * A1)) * std::sin(PI * s / L);
                return th;
            };
            int n = std::max(32, (int) (std::abs(p) / 0.1) + 1);
            double px = 0, py = 0, dx = p / n;
            for (int i = 1; i <= n; ++i) {
                double th = theta(p * i / n), thm = theta(p * (i - 1) / n);
                px += (std::cos(th) + std::cos(thm)) * 0.5 * dx;
                py += (std::sin(th) + std::sin(thm)) * 0.5 * dx;
            }
            double thp = theta(p);
            P = {px, py, 0};
            T = {std::cos(thp), std::sin(thp), 0};
            return true;
        }
        return false;
    }
    // Global (point2d, tangent2d) at local_len along an IfcCurveSegment (parent placed by its
    // IfcAxis2Placement2D, arc length advancing in the sign of SegmentLength).
    bool alignment_seg_eval(const Instance *seg, double local_len, Vec3 &gp, Vec3 &gt) {
        long placement = -1, parent = -1;
        std::vector<double> meas;
        for (const Value &a : seg->args) {
            if (a.is_ref()) {
                if (placement < 0)
                    placement = a.i;
                else
                    parent = a.i;
            } else if (a.is_list() && !a.items.empty() && numeric(a.items[0]))
                meas.push_back(a.items[0].as_double());
        }
        if (parent < 0 || meas.size() < 2)
            return false;
        double seg_start = meas[0], seg_length = meas[1], sgn = seg_length >= 0 ? 1.0 : -1.0;
        Vec3 P, T, P0, T0;
        if (!alignment_parent_eval(parent, seg_start + sgn * local_len, seg_length, P, T))
            return false;
        alignment_parent_eval(parent, seg_start, seg_length, P0, T0);
        if (sgn < 0) {
            T = T * -1.0;
            T0 = T0 * -1.0;
        }
        // placement IfcAxis2Placement2D(Location, RefDirection)
        Vec3 o{0, 0, 0}, rd{1, 0, 0};
        const Instance *pl = inst(placement);
        if (pl) {
            if (!pl->args.empty() && pl->args[0].is_ref())
                o = point(pl->args[0].i);
            if (pl->args.size() > 1 && pl->args[1].is_ref())
                rd = dir(pl->args[1].i);
        }
        double rn = std::hypot(rd.x, rd.y);
        if (rn > 1e-12) {
            rd.x /= rn;
            rd.y /= rn;
        }
        double tn = std::hypot(T0.x, T0.y);
        Vec3 t0 = tn > 1e-12 ? Vec3{T0.x / tn, T0.y / tn, 0} : Vec3{1, 0, 0};
        // R = 2x2 rotation taking t0 -> rd
        double c = t0.x * rd.x + t0.y * rd.y, s = t0.x * rd.y - t0.y * rd.x;
        auto rot = [&](const Vec3 &v) { return Vec3{c * v.x - s * v.y, s * v.x + c * v.y, 0}; };
        Vec3 dp = rot(P - P0);
        gp = {o.x + dp.x, o.y + dp.y, 0};
        gt = rot(T).normalized();
        return true;
    }
    // Sample the IfcCurveSegments of a composite/base curve -> (cumulative arc length s, 2D point).
    void alignment_sample(long curve_id, int n_per, std::vector<double> &s_out, std::vector<Vec3> &p_out) {
        const Instance *in = inst(curve_id);
        if (!in || in->args.empty() || !in->args[0].is_list()) {
            lose_unreadable(curve_id);
            return;
        }
        double s_acc = 0.0;
        std::unordered_set<long> seen;
        size_t again = 0; // points of segments that are named again
        for (const Value &sref : in->args[0].items) {
            if (!sref.is_ref())
                continue;
            const Instance *seg = inst(sref.i);
            if (!seg || !iequals(seg->type, "IFCCURVESEGMENT")) {
                lose_unreadable(sref.i);
                continue;
            }
            double L = 0.0;
            std::vector<double> meas;
            for (const Value &a : seg->args)
                if (a.is_list() && !a.items.empty() && numeric(a.items[0]))
                    meas.push_back(a.items[0].as_double());
            if (meas.size() >= 2)
                L = std::abs(meas[1]);
            if (L < 1e-9)
                continue;
            again += seen.insert(sref.i).second ? 0 : n_per + 1;
            if (again > limits::MAX_REPEATED_PIECES) {
                lose_repeated(curve_id, "a path");
                s_out.clear();
                p_out.clear();
                return;
            }
            for (int i = 0; i <= n_per; ++i) {
                Vec3 gp, gt;
                if (alignment_seg_eval(seg, L * i / n_per, gp, gt)) {
                    s_out.push_back(s_acc + L * i / n_per);
                    p_out.push_back(gp);
                } else {
                    lose(sref.i, "a curve segment on an unreadable curve");
                }
            }
            s_acc += L;
        }
    }
    // A composite/segmented alignment curve of IfcCurveSegments -> planar 3D directrix (z=0).
    std::vector<Vec3> alignment_planar_points(long cid) {
        std::vector<double> s;
        std::vector<Vec3> p;
        alignment_sample(cid, 24, s, p);
        return p;
    }
    // IfcGradientCurve(Segments=vertical gradient, SelfIntersect, BaseCurve=horizontal, EndPoint) ->
    // 3D directrix: horizontal (x,y) from BaseCurve + z(s) interpolated from the vertical gradient.
    std::vector<Vec3> alignment_gradient_points(long cid) {
        const Instance *in = inst(cid);
        if (!in)
            return {};
        long base = (in->args.size() > 2 && in->args[2].is_ref()) ? in->args[2].i : -1;
        std::vector<double> hs;
        std::vector<Vec3> hp;
        if (base >= 0)
            alignment_sample(base, 24, hs, hp); // horizontal (x,y) along s
        else
            alignment_sample(cid, 24, hs, hp); // SegmentedReferenceCurve: sample its own segments
        // vertical gradient z(s): the gradient's own segments give (distance, height) points
        std::vector<double> vs;
        std::vector<Vec3> vp;
        if (iequals(in->type, "IFCGRADIENTCURVE"))
            alignment_sample(cid, 24, vs, vp); // segments (arg 0) are the vertical profile
        std::vector<Vec3> out;
        out.reserve(hp.size());
        for (size_t i = 0; i < hp.size(); ++i) {
            double z = 0.0;
            if (!vp.empty()) { // interpolate height over the vertical profile's (x=distance, y=height)
                double q = hs[i];
                z = vp.front().y;
                for (size_t k = 0; k + 1 < vp.size(); ++k)
                    if ((vp[k].x <= q && q <= vp[k + 1].x) || (vp[k + 1].x <= q && q <= vp[k].x)) {
                        double dxk = vp[k + 1].x - vp[k].x;
                        z = std::abs(dxk) < 1e-12 ? vp[k].y : vp[k].y + (vp[k + 1].y - vp[k].y) * (q - vp[k].x) / dxk;
                        break;
                    } else if (q > vp[k + 1].x)
                        z = vp[k + 1].y;
            }
            out.push_back({hp[i].x, hp[i].y, z});
        }
        return out;
    }
    // A 3-point 3D circular arc (fit the plane through the points, circumcircle, sweep a->b via m).
    static std::vector<Vec3> arc_poly_3d(const Vec3 &a, const Vec3 &m, const Vec3 &b) {
        Vec3 ab = b - a, am = m - a, nrm = ab.cross(am);
        if (nrm.norm() < 1e-12)
            return {a, m, b};
        Vec3 n = nrm.normalized();
        double abab = ab.dot(ab), amam = am.dot(am), abam = ab.dot(am);
        double d = 2.0 * (abab * amam - abam * abam);
        if (std::abs(d) < 1e-18)
            return {a, m, b};
        Vec3 c = a + ab * ((amam * (abab - abam)) / d) + am * ((abab * (amam - abam)) / d);
        double r = (a - c).norm();
        Vec3 u = (a - c).normalized(), v = n.cross(u);
        auto ang = [&](const Vec3 &p) {
            Vec3 rp = p - c;
            return std::atan2(rp.dot(v), rp.dot(u));
        };
        double ta = ang(a), tm = ang(m), tb = ang(b);
        auto wrap = [](double x) {
            while (x < 0)
                x += 2 * PI;
            while (x >= 2 * PI)
                x -= 2 * PI;
            return x;
        };
        double dab = wrap(tb - ta), dam = wrap(tm - ta);
        double sweep = (dam <= dab) ? dab : dab - 2 * PI;
        int ns = std::max(2, (int) std::ceil(std::abs(sweep) / (2 * PI) * 64));
        std::vector<Vec3> out;
        out.reserve(ns + 1);
        for (int i = 0; i <= ns; ++i) {
            double th = ta + sweep * i / ns;
            out.push_back(c + u * (r * std::cos(th)) + v * (r * std::sin(th)));
        }
        return out;
    }
    // A 3D directrix curve -> ordered polyline. Covers IfcPolyline, IfcIndexedPolyCurve (3D, arc-aware),
    // and IfcCompositeCurve (chained parent curves). Other bases yield empty (-> the sweep is skipped).
    std::vector<Vec3> directrix_points(long cid) {
        path_pieces_.clear();
        return path_points(cid, 0);
    }
    std::vector<Vec3> path_points(long cid, int depth) {
        const Instance *in = inst(cid);
        if (!in)
            return {};
        std::string_view t = in->type;
        auto push = [](std::vector<Vec3> &pts, const Vec3 &p) {
            if (pts.empty() || (pts.back() - p).norm() > 1e-9)
                pts.push_back(p);
        };
        if (iequals(t, "IFCPOLYLINE"))
            return point_list(in->args.empty() ? Value{} : in->args[0]);
        if (iequals(t, "IFCINDEXEDPOLYCURVE")) {
            std::vector<Vec3> coords = point_list_3d(ref_arg(*in, 0)), pts;
            auto at = [&](long i) { return (i >= 1 && (size_t) i < coords.size()) ? coords[i] : Vec3{0, 0, 0}; };
            const Value *segs = (in->args.size() > 1 && in->args[1].is_list()) ? &in->args[1] : nullptr;
            if (segs && !segs->items.empty()) {
                for (size_t k = 0; k + 1 < segs->items.size(); k += 2) {
                    const Value &kw = segs->items[k], &al = segs->items[k + 1];
                    if (kw.kind != adacpp::step::Kind::Keyword || !al.is_list() || al.items.empty() ||
                        !al.items[0].is_list())
                        continue;
                    const auto &ix = al.items[0].items;
                    if (iequals(kw.s, "IFCARCINDEX") && ix.size() == 3) {
                        for (const Vec3 &q : arc_poly_3d(at(ix[0].i), at(ix[1].i), at(ix[2].i)))
                            push(pts, q);
                    } else
                        for (const Value &iv : ix)
                            push(pts, at(iv.kind == adacpp::step::Kind::Int ? iv.i : (long) iv.as_double()));
                }
            } else
                for (size_t i = 1; i < coords.size(); ++i)
                    push(pts, coords[i]);
            return pts;
        }
        // Alignment directrixes: an IfcGradientCurve (horizontal composite + vertical gradient) or a
        // composite/segmented curve of IfcCurveSegments (line/arc/clothoid/cosine-spiral transitions).
        if (iequals(t, "IFCGRADIENTCURVE") || iequals(t, "IFCSEGMENTEDREFERENCECURVE"))
            return alignment_gradient_points(cid);
        if (iequals(t, "IFCCURVESEGMENT")) { // a single alignment segment (IfcAlignmentSegment axis)
            double L = 0.0;
            std::vector<double> meas;
            for (const Value &a : in->args)
                if (a.is_list() && !a.items.empty() && numeric(a.items[0]))
                    meas.push_back(a.items[0].as_double());
            if (meas.size() >= 2)
                L = std::abs(meas[1]);
            std::vector<Vec3> pts;
            if (L > 1e-9)
                for (int i = 0; i <= 24; ++i) {
                    Vec3 gp, gt;
                    if (alignment_seg_eval(in, L * i / 24, gp, gt))
                        pts.push_back(gp);
                    else
                        lose(cid, "a curve segment on an unreadable curve");
                }
            return pts;
        }
        if ((iequals(t, "IFCCOMPOSITECURVE")) && !in->args.empty() && in->args[0].is_list()) {
            // alignment composite: its segments are IfcCurveSegment (not IfcCompositeCurveSegment)
            for (const Value &sref : in->args[0].items)
                if (sref.is_ref()) {
                    const Instance *s0 = inst(sref.i);
                    if (s0 && iequals(s0->type, "IFCCURVESEGMENT"))
                        return alignment_planar_points(cid);
                    break;
                }
        }
        if (iequals(t, "IFCCOMPOSITECURVE") && !in->args.empty() && in->args[0].is_list()) {
            std::vector<Vec3> pts;
            const adacpp::step::RecordPath::Step on(path_, cid);
            if (!on) {
                lose_circular(cid);
                return pts;
            }
            if (depth >= limits::MAX_NESTING) {
                lose_over(cid, "curves nested too deeply");
                return pts;
            }
            size_t pieces = 0;
            for (const Value &sref : in->args[0].items)
                if (sref.is_ref()) {
                    const Instance *seg = inst(sref.i); // IfcCompositeCurveSegment(Transition,Same,ParentCurve)
                    if (seg && seg->args.size() > 2 && seg->args[2].is_ref()) {
                        const long of = seg->args[2].i;
                        std::shared_ptr<const std::vector<Vec3>> part;
                        if (!path_pieces_.too_many(pieces, of)) // for one named again, before it is read again
                            part = path_pieces_.part(
                                of, [&] { return path_points(of, depth + 1); },
                                [](const std::vector<Vec3> &points) { return points.size(); });
                        pieces += path_pieces_.pieces(of);
                        if (path_pieces_.too_many(pieces)) {
                            lose_repeated(cid, "a path");
                            return {};
                        }
                        for (const Vec3 &p : *part)
                            push(pts, p);
                    } else {
                        lose_unreadable(sref.i);
                    }
                }
            path_pieces_.consists_of(cid, pieces);
            return pts;
        }
        lose_unreadable(cid); // a whole path, or the stretch of one that a segment covers
        return {};
    }
    // Disk/annulus swept along a directrix -> SweepN with rotation-minimising (parallel-transport)
    // per-station frames, so the circular profile doesn't twist. Mirrors adapy's _sweep_frames.
    std::shared_ptr<SweepN> mk_swept_disk(const std::vector<Vec3> &pts, double radius, double inner) {
        if (pts.size() < 2 || radius <= 0)
            return nullptr;
        int n = (int) pts.size();
        std::vector<Vec3> tan(n);
        for (int i = 0; i < n; ++i) {
            Vec3 tv = (i == 0) ? pts[1] - pts[0] : (i == n - 1) ? pts[n - 1] - pts[n - 2] : pts[i + 1] - pts[i - 1];
            tan[i] = tv.norm() > 1e-12 ? tv.normalized() : Vec3{0, 0, 1};
        }
        auto sw = std::make_shared<SweepN>();
        sw->frame = Frame{}; // origin/dir_x/dir_y are already world
        sw->origin.resize(n);
        sw->dir_x.resize(n);
        sw->dir_y.resize(n);
        Vec3 up = std::abs(tan[0].z) < 0.9 ? Vec3{0, 0, 1} : Vec3{1, 0, 0};
        Vec3 dx = (up - tan[0] * tan[0].dot(up)).normalized();
        for (int i = 0; i < n; ++i) {
            if (i > 0) { // parallel-transport dx across the tangent turn (Rodrigues)
                Vec3 axis = tan[i - 1].cross(tan[i]);
                double s = axis.norm(), cth = tan[i - 1].dot(tan[i]);
                if (s > 1e-9) {
                    axis = axis * (1.0 / s);
                    double ang = std::atan2(s, cth);
                    dx = dx * std::cos(ang) + axis.cross(dx) * std::sin(ang) +
                         axis * (axis.dot(dx) * (1 - std::cos(ang)));
                }
            }
            Vec3 ortho = dx - tan[i] * tan[i].dot(dx);
            if (ortho.norm() < 1e-9) { // dx drifted parallel to the tangent — reseed perpendicular
                Vec3 up = std::abs(tan[i].z) < 0.9 ? Vec3{0, 0, 1} : Vec3{1, 0, 0};
                ortho = up - tan[i] * tan[i].dot(up);
            }
            dx = ortho.normalized();
            sw->origin[i] = pts[i];
            sw->dir_x[i] = dx;
            sw->dir_y[i] = tan[i].cross(dx);
        }
        std::vector<std::vector<Vec3>> holes;
        if (inner > 1e-9)
            holes.push_back(circle_poly(inner));
        sw->profile = make_profile(circle_poly(radius), holes);
        sw->disk_radius = radius;
        sw->disk_inner = holes.empty() ? 0.0 : inner;
        return sw->profile ? sw : nullptr;
    }
    // IfcCartesianPointList3D(CoordList) -> 1-based point array (index 0 is a placeholder).
    std::vector<Vec3> point_list_3d(long id) {
        std::vector<Vec3> pts{{0, 0, 0}};
        const Instance *pl = inst(id);
        if (pl && !pl->args.empty() && pl->args[0].is_list())
            for (const Value &row : pl->args[0].items)
                if (row.is_list() && row.items.size() >= 3)
                    pts.push_back({row.items[0].as_double(), row.items[1].as_double(), row.items[2].as_double()});
        return pts;
    }
    // False when the list has no such point.
    static bool push_pt(std::vector<Vec3> &poly, const std::vector<Vec3> &pts, const Value &iv) {
        long ix = (iv.kind == adacpp::step::Kind::Int) ? iv.i : (long) iv.as_double(); // 1-based CoordIndex
        if (ix < 1 || (size_t) ix >= pts.size())
            return false;
        poly.push_back(pts[ix]);
        return true;
    }
    // Iterate a COPIED list of face ref-ids, invoking emit(id) per face, dropping cache_ (parsed
    // statements) every 1024 faces when bounding is on. Callers MUST copy the ids out first: the clear
    // frees the parent shell/faceset Instance, so iterating its arg list in place would use-after-free
    // (same hazard the STEP reader guards). Built geometry (surf_cache_) + persistent maps are kept.
    // The drop evicts only what was parsed SINCE this loop started (recent_ past `mark`): the faces' own
    // sub-entities. Everything parsed before -- the product, its representation, the shell, a mapped
    // item, a boolean's first operand -- stays valid for the callers up the stack that still hold it.
    template <class Emit> void iter_faces_bounded(const std::vector<long> &face_ids, Emit emit) {
        const size_t mark = recent_.size();
        if (corners_over_ && in_openings_ && !face_ids.empty())
            lose_over(face_ids[0], TOO_MANY_CORNERS); // its opening isn't cut, and that is why
        for (size_t i = 0; i < face_ids.size(); ++i) {
            const size_t k = face_seen_++; // the face window (set_face_window) counts every face here
            if (k >= face_lo_ && k < face_hi_ && !corners_over_ &&
                (!face_records_ || face_records_->count(face_ids[i])))
                emit(face_ids[i]);
            if (bound_cache_ && (i & 1023u) == 1023u) {
                for (size_t r = mark; r < recent_.size(); ++r)
                    cache_.erase(recent_[r]);
                recent_.resize(mark);
            }
        }
    }

    using Kind = ShellN::Kind;
    using Called = ShellN::Called;
    // The faces of `out` from `first` on are a shell.
    static void add_shell(SolidItemN &out, size_t first, Kind kind, Called called) {
        if (out.faces.size() > first)
            out.shells.push_back({kind, first, out.faces.size() - first, called});
    }
    // Whether the file says .T. An optional flag that is .F. is taken for one that is left out: a set of faces that
    // close is a solid with either.
    static bool is_true(const Instance &in, size_t i) {
        return i < in.args.size() && in.args[i].kind == adacpp::step::Kind::Enum && in.args[i].s == "T";
    }
    // A shell (IfcClosedShell/IfcOpenShell/IfcConnectedFaceSet): CfsFaces (arg 0) is a list of IfcFace.
    // `of_solid`: it is that of a solid, and closed whatever its type.
    void add_shell_faces(long shell_id, SolidItemN &out, bool of_solid = false) {
        const Instance *sh = inst(shell_id);
        if (!sh || sh->args.empty() || !sh->args[0].is_list()) {
            lose_unreadable(shell_id);
            return;
        }
        const Called called = of_solid || iequals(sh->type, "IFCCLOSEDSHELL") ? Called::Closed
                              : iequals(sh->type, "IFCOPENSHELL")             ? Called::Open
                                                                              : Called::Neither;
        const size_t first = out.faces.size();
        std::vector<long> face_ids;
        face_ids.reserve(sh->args[0].items.size());
        for (const Value &fref : sh->args[0].items) // copy first — iter_faces_bounded may clear cache_
            if (fref.is_ref())
                face_ids.push_back(fref.i);
        std::vector<int64_t> records;
        iter_faces_bounded(face_ids, [&](long fid) {
            if (auto f = face(fid)) {
                out.faces.push_back(f);
                if (face_windowed())
                    records.push_back(fid);
            }
        });
        const Kind kind = of_solid ? Kind::Outer : Kind::Sheet;
        if (called == Called::Closed && !face_windowed() &&
            !corners_over_) // a part of a shell doesn't tell: see SlicedLoops
            loops_.add(turn_loops_by_neighbours(out.faces, first, kind));
        add_shell(out, first, kind, called);
        if (out.faces.size() > first) {
            out.shells.back().number = shell_seen_;
            out.shells.back().records = std::move(records);
        }
        ++shell_seen_;
    }
    // A profile's outer outline as a polygon, with points along its arcs.
    static std::vector<Vec3> corners_of(const FaceSurfaceN &profile) {
        if (profile.bounds.empty() || !profile.bounds[0].loop)
            return {};
        return profile.bounds[0].loop->discretize(0.0, PI / 32);
    }
    // Loose world bbox of a SolidItemN that is no boolean (over-estimate is fine — only used to size a half-space box).
    bool solid_item_bbox(const SolidItemN &it, Vec3 &mn, Vec3 &mx) {
        std::vector<Vec3> pts;
        if (it.extrusion && it.extrusion->profile && !it.extrusion->profile->bounds.empty() &&
            it.extrusion->profile->bounds[0].loop) {
            const auto &ex = *it.extrusion;
            Vec3 d = ex.direction * ex.depth;
            for (const Vec3 &p : corners_of(*ex.profile)) {
                pts.push_back(ex.frame.to_world(p.x, p.y, 0));
                pts.push_back(ex.frame.to_world(p.x + d.x, p.y + d.y, d.z));
            }
        } else if (it.revolve && it.revolve->profile && !it.revolve->profile->bounds.empty() &&
                   it.revolve->profile->bounds[0].loop) {
            const auto &rv = *it.revolve;
            Vec3 axd = rv.axis_dir.norm() > 1e-9 ? rv.axis_dir.normalized() : Vec3{0, 1, 0};
            double rmax = 0;
            std::vector<Vec3> w;
            for (const Vec3 &p : corners_of(*rv.profile)) {
                Vec3 rel = p - rv.axis_origin;
                rmax = std::max(rmax, (rel - axd * axd.dot(rel)).norm());
                w.push_back(rv.frame.to_world(p.x, p.y, p.z));
            }
            Vec3 e{rmax, rmax, rmax}; // expand for the swept circle (loose)
            for (const Vec3 &p : w) {
                pts.push_back(p + e);
                pts.push_back(p - e);
            }
        } else if (!it.faces.empty()) {
            for (const auto &f : it.faces)
                for (const auto &b : f->bounds)
                    if (b.loop) {
                        if (b.loop->is_poly)
                            for (const Vec3 &p : b.loop->polygon)
                                pts.push_back(p);
                        else
                            for (const auto &e : b.loop->edges) {
                                pts.push_back(e.start);
                                pts.push_back(e.end);
                            }
                    }
        }
        if (pts.empty())
            return false;
        mn = mx = pts[0];
        for (const Vec3 &p : pts) {
            mn.x = std::min(mn.x, p.x);
            mn.y = std::min(mn.y, p.y);
            mn.z = std::min(mn.z, p.z);
            mx.x = std::max(mx.x, p.x);
            mx.y = std::max(mx.y, p.y);
            mx.z = std::max(mx.z, p.z);
        }
        return true;
    }
    // IfcHalfSpaceSolid(BaseSurface=IfcPlane, AgreementFlag) -> a finite box (extrusion) on the material
    // side of the plane, sized to cover the reference bbox so the boolean DIFFERENCE clips correctly.
    std::shared_ptr<ExtrusionN> mk_halfspace(const Instance *in, const Vec3 *refmin, const Vec3 *refmax) {
        if (!refmin || !refmax)
            return nullptr;                            // no reference extent -> can't bound a half-space -> skip (OCC)
        const Instance *plane = inst(ref_arg(*in, 0)); // IfcPlane(Position)
        if (!plane)
            return nullptr;
        Frame pf = axis2(ref_arg(*plane, 0)); // o on the plane, z = normal
        bool agree = !(in->args.size() > 1 && in->args[1].kind == adacpp::step::Kind::Enum && in->args[1].s == "F");
        Vec3 hd = agree ? Vec3{-pf.z.x, -pf.z.y, -pf.z.z} : pf.z; // material side (sign validated vs OCC)
        Vec3 c{(refmin->x + refmax->x) / 2, (refmin->y + refmax->y) / 2, (refmin->z + refmax->z) / 2};
        double S = (*refmax - *refmin).norm() * 1.5 + 1e-6;
        Vec3 cp = c - pf.z * pf.z.dot(c - pf.o); // project the centre onto the cutting plane
        Frame F;
        F.o = cp;
        F.z = hd.normalized();
        Vec3 t = std::abs(F.z.dot(pf.x)) < 0.9 ? pf.x : pf.y;
        F.x = (t - F.z * F.z.dot(t)).normalized();
        F.y = F.z.cross(F.x);
        auto ex = std::make_shared<ExtrusionN>();
        ex->profile = make_poly_profile({{-S, -S, 0}, {S, -S, 0}, {S, S, 0}, {-S, S, 0}});
        ex->frame = F;
        ex->direction = {0, 0, 1}; // local Z = hd, into the material
        ex->depth = S;
        return ex->profile ? ex : nullptr;
    }
    // Append an IfcShapeRepresentation item's geometry to root. Brep faces concatenate across items; a
    // procedural solid (extrusion/revolve/CSG primitive/boolean) is one-per-root. IfcMappedItem places.
    void resolve_item(long id, NgeomRoot &root) {
        if (body_over_ || lost_items_.count(id))
            return;
        const Instance *in = inst(id);
        if (!in) {
            lose_unreadable(id);
            return;
        }
        if (iequals(in->type, "IFCMAPPEDITEM")) {
            // (MappingSource=IfcRepresentationMap, MappingTarget=IfcCartesianTransformationOperator3D)
            // Read everything needed from `in` / the map first: resolving an item may drop cache_ mid-shell
            // (enable_cache_bounding), which frees them.
            const adacpp::step::RecordPath::Step on(path_, id);
            if (!on) {
                lose(id, MAPS_ITSELF);
                return;
            }
            const std::array<float, 16> placed = item_matrix(*in);
            std::vector<long> items;
            const Instance *rm = inst(ref_arg(*in, 0));
            if (rm && rm->args.size() > 1) {
                // RepresentationMap.MappedRepresentation (arg 1) -> IfcShapeRepresentation.Items.
                const Instance *sr = inst(ref_arg(*rm, 1));
                if (sr && sr->args.size() > 3 && sr->args[3].is_list())
                    for (const Value &it : sr->args[3].items)
                        if (it.is_ref())
                            items.push_back(it.i);
            }
            if (items.empty())
                lose_unreadable(id);
            if (!enter_mapped(id, uses_.size() >= limits::MAX_PLACES || placed_faces_ >= limits::MAX_MAPPED_FACES))
                return;
            const size_t first = uses_.size();
            for (long iid : items)
                resolve_item(iid, root); // appends the brep faces (shared geometry)
            mapped_path_.pop_back();
            if (!body_over_ && (uses_.size() > limits::MAX_PLACES || placed_faces_ > limits::MAX_MAPPED_FACES)) {
                mapped_over_ = true; // its map names an item again and again
                lose_over(id, mapped_path_.empty() ? TOO_MUCH_MAPPED : TOO_MANY_MAPPED);
            }
            place_uses(placed, first);
            return;
        }
        // Curve-only body (alignment axis / reference curve / a bare curve rep item) -> a polyline
        // rendered as GL_LINES. Reuse the directrix sampler (handles gradient/segmented/composite/
        // polyline/indexed + alignment clothoid/cant).
        if (iequals(in->type, "IFCGRADIENTCURVE") || iequals(in->type, "IFCSEGMENTEDREFERENCECURVE") ||
            iequals(in->type, "IFCCOMPOSITECURVE") || iequals(in->type, "IFCPOLYLINE") ||
            iequals(in->type, "IFCINDEXEDPOLYCURVE") || iequals(in->type, "IFCTRIMMEDCURVE") ||
            iequals(in->type, "IFCCURVESEGMENT")) {
            in_curve_item_ = true;
            std::vector<Vec3> pts = directrix_points(id);
            const bool taken = take_corners(id, 1 + pts.size());
            in_curve_item_ = false;
            if (!taken)
                return;
            if (pts.size() >= 2) {
                root.polylines.push_back(std::move(pts));
                uses_.push_back({ItemUse::Curve, false, id});
            } else
                root.recognized_empty = true; // recognized curve, but degenerate (e.g. zero-length segment)
            return;
        }
        if (is_annotation_type(in->type))
            return; // no part of the body
        if (const auto faces = face_items_.find(id); faces != face_items_.end()) {
            placed_faces_ += faces->second;
            uses_.push_back({ItemUse::Faces, false, id});
            return;
        }
        if (id == solid_src_ && root.faces.empty() && (root.extrusion || root.revolve || root.boolean || root.sweep)) {
            uses_.push_back({ItemUse::Solid, false, id}); // the same solid in another place
            return;
        }
        const size_t told = loss_.calls;
        const size_t seen = face_seen_;
        in_curve_item_ = is_curve_type(in->type); // one this reader has no polyline for
        SolidItemN it = resolve_solid_item(id);
        if (!solid_ok(it)) {
            // Nothing for this item: unsupported geometry, unless its faces are all outside the window.
            if (face_seen_ == seen || !face_windowed()) {
                lose_unless(told, id);
                lost_items_.insert(id);
            } else {
                use_faces(id, root.faces.size(), 0, face_seen_ - seen);
            }
            in_curve_item_ = false;
            return;
        }
        if (!it.faces.empty() && !it.extrusion && !it.revolve && !it.boolean) {
            if (root.extrusion || root.revolve || root.boolean || root.sweep) { // brep + a procedural solid
                mixed_ = true;
                return;
            }
            use_faces(id, root.faces.size(), it.faces.size(), face_seen_ - seen);
            for (ShellN s : it.shells) {
                s.first += root.faces.size();
                root.shells.push_back(s);
            }
            for (auto &f : it.faces) // brep faces concatenate across items
                root.faces.push_back(f);
        } else if (claim_solid(root, id)) {
            root.extrusion = it.extrusion;
            root.revolve = it.revolve;
            root.boolean = it.boolean;
            root.sweep = it.sweep;
            uses_.push_back({ItemUse::Solid, false, id});
        } else if (it.sweep && !root.sweep) {
            uses_.push_back({ItemUse::Solid, false, id});
            root.sweep = it.sweep; // what stays of a mixed product, in any order of its items
        }
    }
    bool face_windowed() const {
        return face_lo_ != 0 || face_hi_ != (size_t) -1;
    }
    // Items that place or label something and have no extent of their own.
    static bool is_annotation_type(std::string_view t) {
        static const char *kinds[] = {"IFCCARTESIANPOINT", "IFCPOINTONCURVE",      "IFCPOINTONSURFACE",
                                      "IFCVERTEXPOINT",    "IFCTEXTLITERAL",       "IFCTEXTLITERALWITHEXTENT",
                                      "IFCBOUNDINGBOX",    "IFCANNOTATIONFILLAREA"};
        for (const char *k : kinds)
            if (iequals(t, k))
                return true;
        return false;
    }
    static bool is_curve_type(std::string_view t) {
        static const char *kinds[] = {"IFCLINE",
                                      "IFCPOLYLINE",
                                      "IFCINDEXEDPOLYCURVE",
                                      "IFCCOMPOSITECURVE",
                                      "IFCCURVESEGMENT",
                                      "IFCGRADIENTCURVE",
                                      "IFCSEGMENTEDREFERENCECURVE",
                                      "IFCCIRCLE",
                                      "IFCELLIPSE",
                                      "IFCTRIMMEDCURVE",
                                      "IFCBSPLINECURVEWITHKNOTS",
                                      "IFCRATIONALBSPLINECURVEWITHKNOTS",
                                      "IFCOFFSETCURVE2D",
                                      "IFCOFFSETCURVE3D",
                                      "IFCOFFSETCURVEBYDISTANCES",
                                      "IFCPOLYNOMIALCURVE",
                                      "IFCGEOMETRICCURVESET"};
        for (const char *k : kinds)
            if (iequals(t, k))
                return true;
        return false;
    }
    using Mat4 = ifc_transform::Mat4;
    // Where a mapped item puts the items of its map. IfcRepresentationMap.MappingOrigin is the coordinate system they
    // are stated in, and the MappingTarget is applied to what that gives: target * origin. In double precision, as a
    // far origin and a target that takes it back cancel out.
    std::array<float, 16> item_matrix(const Instance &item) {
        Mat4 m = op_matrix(ref_arg(item, 1));
        const Instance *rm = inst(ref_arg(item, 0));
        const long origin = rm ? ref_arg(*rm, 0) : 0;
        if (const Instance *at = inst(origin)) {
            Frame f;
            if (iequals(at->type, "IFCAXIS2PLACEMENT2D")) // (Location, RefDirection)
                f = Frame::from_axis_ref(at->args.empty() ? Vec3{} : point(ref_arg(*at, 0)), {0, 0, 1},
                                         ref_arg(*at, 1) ? dir(ref_arg(*at, 1)) : Vec3{1, 0, 0});
            else
                f = axis2(origin);
            const Mat4 o = {f.x.x, f.x.y, f.x.z, 0, f.y.x, f.y.y, f.y.z, 0,
                            f.z.x, f.z.y, f.z.z, 0, f.o.x, f.o.y, f.o.z, 1};
            if (o != solid_transform::widen(IDENTITY))
                m = solid_transform::multiply(m, o);
        } else if (origin) {
            lose_unreadable(origin);
        }
        return narrow(m);
    }
    static std::array<float, 16> narrow(const Mat4 &m) {
        std::array<float, 16> r{};
        for (int k = 0; k < 16; ++k)
            r[k] = (float) m[k];
        return r;
    }
    // IfcCartesianTransformationOperator3D(Axis1,Axis2,LocalOrigin,Scale,Axis3[,Scale2,Scale3]), or
    // ...2D(Axis1,Axis2,LocalOrigin,Scale[,Scale2]) -> column-major. Scale (default 1) scales all axes; the NonUniform
    // subtypes add the others, each Scale where it isn't given.
    Mat4 op_matrix(long id) {
        const Instance *in = inst(id);
        if (!in) {
            if (id)
                lose_unreadable(id);
            return solid_transform::widen(IDENTITY);
        }
        const bool flat = iequals(in->type, "IFCCARTESIANTRANSFORMATIONOPERATOR2D") ||
                          iequals(in->type, "IFCCARTESIANTRANSFORMATIONOPERATOR2DNONUNIFORM");
        Vec3 given[3];
        const auto axis = [&](int k, size_t arg) -> const Vec3 * {
            const long ref = ref_arg(*in, arg);
            if (!ref)
                return nullptr;
            given[k] = dir(ref);
            return &given[k];
        };
        auto [ax, ay, az] = step::operator_axes(axis(0, 0), axis(1, 1), axis(2, 4), flat);
        const Vec3 o = ref_arg(*in, 2) ? point(ref_arg(*in, 2)) : Vec3{};
        const auto scale_at = [&](size_t i, double dflt) {
            return i < in->args.size() && numeric(in->args[i]) ? in->args[i].as_double() : dflt;
        };
        const double s1 = scale_at(3, 1.0);
        double s2 = s1, s3 = s1;
        if (iequals(in->type, "IFCCARTESIANTRANSFORMATIONOPERATOR3DNONUNIFORM")) {
            s2 = scale_at(5, s1);
            s3 = scale_at(6, s1);
        } else if (flat) {
            s2 = scale_at(4, s1); // only the NonUniform one has it
        }
        ax = ax * s1;
        ay = ay * s2;
        az = az * s3;
        return {ax.x, ax.y, ax.z, 0, ay.x, ay.y, ay.z, 0, az.x, az.y, az.z, 0, o.x, o.y, o.z, 1};
    }
    // 4x4 column-major (glTF) multiply R = A*B.
    static std::array<float, 16> mat_mul(const std::array<float, 16> &A, const std::array<float, 16> &B) {
        std::array<float, 16> R{};
        for (int c = 0; c < 4; ++c)
            for (int r = 0; r < 4; ++r) {
                float s = 0;
                for (int k = 0; k < 4; ++k)
                    s += A[k * 4 + r] * B[c * 4 + k];
                R[c * 4 + r] = s;
            }
        return R;
    }
    // ---- rigid-transform helpers for IfcRelVoidsElement (move an opening into its host's frame) ----
    // Inverse of a rigid 4x4 (column-major): [R|t] -> [R^T | -R^T t].
    static std::array<float, 16> rigid_inverse(const std::array<float, 16> &M) {
        std::array<float, 16> r{};
        r[0] = M[0];
        r[1] = M[4];
        r[2] = M[8]; // R^T columns
        r[4] = M[1];
        r[5] = M[5];
        r[6] = M[9];
        r[8] = M[2];
        r[9] = M[6];
        r[10] = M[10];
        float tx = M[12], ty = M[13], tz = M[14];
        r[12] = -(M[0] * tx + M[1] * ty + M[2] * tz); // -R^T t
        r[13] = -(M[4] * tx + M[5] * ty + M[6] * tz);
        r[14] = -(M[8] * tx + M[9] * ty + M[10] * tz);
        r[15] = 1.0f;
        return r;
    }
    static Vec3 xform_dir(const std::array<float, 16> &M, const Vec3 &v) {
        return {M[0] * v.x + M[4] * v.y + M[8] * v.z, M[1] * v.x + M[5] * v.y + M[9] * v.z,
                M[2] * v.x + M[6] * v.y + M[10] * v.z};
    }
    static Vec3 xform_pt(const std::array<float, 16> &M, const Vec3 &p) {
        Vec3 r = xform_dir(M, p);
        return {r.x + M[12], r.y + M[13], r.z + M[14]};
    }
    static void xform_frame(Frame &f, const std::array<float, 16> &M) {
        f.o = xform_pt(M, f.o);
        f.x = xform_dir(M, f.x);
        f.y = xform_dir(M, f.y);
        f.z = xform_dir(M, f.z);
    }
    // Move a solid operand into a new coordinate frame by transforming its placement frame(s). Handles
    // the frame-placed solids (extrude/revolve/sweep) + nested booleans; returns false for face-set
    // operands (no single frame to move) so the caller skips that cut rather than misplace it.
    bool xform_solid_item(SolidItemN &item, const std::array<float, 16> &M) {
        std::vector<SolidItemN *> open{&item};
        std::unordered_set<const BooleanN *> moved; // one that several others share is moved once
        while (!open.empty()) {
            SolidItemN &it = *open.back();
            open.pop_back();
            if (it.boolean) {
                if (it.boolean.use_count() > 1 && !moved.insert(it.boolean.get()).second)
                    continue;
                open.push_back(&it.boolean->b);
                open.push_back(&it.boolean->a);
            } else if (!xform_one(it, M)) {
                return false;
            }
        }
        return true;
    }
    bool xform_one(SolidItemN &it, const std::array<float, 16> &M) {
        if (it.extrusion) {
            Frame &f = it.extrusion->frame;
            xform_frame(f, M);
            if (it.extrusion->profile && ngeom::has_arcs(*it.extrusion->profile))
                f = Frame::from_axis_ref(f.o, f.z, f.x); // M is in single precision, which leaves no circle round
            return true;
        }
        if (it.revolve) {
            xform_frame(it.revolve->frame, M);
            it.revolve->axis_origin = xform_pt(M, it.revolve->axis_origin);
            it.revolve->axis_dir = xform_dir(M, it.revolve->axis_dir);
            return true;
        }
        if (it.sweep) {
            xform_frame(it.sweep->frame, M);
            return true;
        }
        return false; // face-set operand — no single frame; skip this cut
    }
    static constexpr std::array<float, 16> IDENTITY = {1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1};

    static constexpr const char *TOO_MANY_MAPPED = "too many mapped items inside others",
                                *TOO_MUCH_MAPPED = "too many items placed by mapped items";
    static constexpr const char *MAPS_ITSELF = "a mapped item that contains itself";
    // Put a mapped item on the path, which its caller takes it off again. False, with the reason recorded, when the
    // limits are reached. `full`: what they have brought so far is as much as it may be. One that is in no other isn't
    // counted, as the file has a record or a reference for each, but what it brings is.
    bool enter_mapped(long id, bool full) {
        const char *why = nullptr;
        if (mapped_path_.size() >= limits::MAX_MAPPED_DEPTH)
            why = "mapped items nested too deeply";
        else if (const bool nested = !mapped_path_.empty(); nested || full) {
            asked_ += in_openings_;
            nested_mapped_ += nested;
            if (mapped_over_ || full || nested_mapped_ > limits::MAX_NESTED_MAPPED) {
                why = nested ? TOO_MANY_MAPPED : TOO_MUCH_MAPPED;
                mapped_over_ = true;
            }
        }
        if (why)
            lose_over(id, why);
        else
            mapped_path_.push_back(id);
        return !why;
    }
    static void clear_body(NgeomRoot &root) {
        root.faces.clear();
        root.shells.clear();
        root.extrusion = nullptr;
        root.revolve = nullptr;
        root.sweep = nullptr;
        root.boolean = nullptr;
        root.polylines.clear();
        root.transforms.clear();
    }
    // `seen`: of `count` and of those outside of the face window together.
    void use_faces(long id, size_t from, size_t count, size_t seen) {
        face_items_[id] = seen;
        placed_faces_ += seen;
        uses_.push_back({ItemUse::Faces, false, id, from, count});
    }
    // The items used since `first` are those of one mapped item: put them under its matrix.
    void place_uses(const std::array<float, 16> &m, size_t first) {
        for (size_t k = first; k < uses_.size(); ++k) {
            uses_[k].matrix = uses_[k].placed ? mat_mul(m, uses_[k].matrix) : m;
            uses_[k].placed = true;
        }
    }
    // The placements of the root, from those of its items.
    void place_body(NgeomRoot &root) {
        if (body_over_) { // any part of it would be an arbitrary one
            clear_body(root);
            return;
        }
        const auto is_faces = [](const ItemUse &u) { return u.kind == ItemUse::Faces; };
        const ItemUse::Kind kind = root.extrusion || root.revolve || root.sweep || root.boolean ? ItemUse::Solid
                                   : std::any_of(uses_.begin(), uses_.end(), is_faces)          ? ItemUse::Faces
                                                                                                : ItemUse::Curve;
        // An item that is not placed stands where it is, beside its placed copies. Not a curve, nor a solid of a mixed
        // product: what stays of that may be another one.
        const bool placed_only = kind == ItemUse::Curve || mixed_;
        std::erase_if(uses_, [&](const ItemUse &u) { return u.kind != kind || (placed_only && !u.placed); });
        if (std::none_of(uses_.begin(), uses_.end(), [](const ItemUse &u) { return u.placed; }))
            return;
        if (kind != ItemUse::Curve &&
            std::any_of(uses_.begin(), uses_.end(), [](const ItemUse &u) { return may_flatten(u.matrix); }))
            drop_flattened_uses(root);
        if (kind == ItemUse::Faces && !share_placements()) {
            lose(0, "bodies of faces that are not all placed alike");
            clear_body(root);
            return;
        }
        root.transforms.reserve(uses_.size());
        for (const ItemUse &u : uses_)
            if (kind != ItemUse::Curve || root.transforms.empty() || root.transforms.back() != u.matrix)
                root.transforms.push_back(u.matrix); // the curves of one mapped item have one
    }
    // A root gives all of its faces every one of its placements. Leaves each placement once in uses_ where the items
    // are different ones; false when they don't have the same.
    bool share_placements() {
        const auto differs = [&](auto ItemUse::*part) {
            return std::any_of(uses_.begin(), uses_.end(),
                               [&](const ItemUse &u) { return u.*part != uses_.front().*part; });
        };
        if (!differs(&ItemUse::id))
            return true;
        if (!differs(&ItemUse::matrix)) {
            uses_.resize(1);
            return true;
        }
        return share_several();
    }
    [[gnu::noinline, gnu::cold]] bool share_several() {
        std::map<long, std::set<std::array<float, 16>>> places;
        for (const ItemUse &u : uses_)
            places[u.id].insert(u.matrix);
        const auto &all = places.begin()->second;
        for (const auto &[id, own] : places)
            if (own != all)
                return false;
        uses_.clear();
        for (const std::array<float, 16> &m : all)
            uses_.push_back({ItemUse::Faces, true, 0, 0, 0, m});
        return true;
    }
    static bool flattens(const std::array<float, 16> &m) {
        return ifc_transform::split(solid_transform::widen(m)).fit == ifc_transform::Fit::Degenerate;
    }
    // Whether to ask flattens(): true for every matrix that split() calls degenerate, by a wide margin. The determinant
    // over the lengths of the columns is the product of the two sines that split() wants above 1e-9.
    static bool may_flatten(const std::array<float, 16> &m) {
        const Vec3 x{m[0], m[1], m[2]}, y{m[4], m[5], m[6]}, z{m[8], m[9], m[10]};
        const double volume = x.cross(y).dot(z), xx = x.dot(x), yy = y.dot(y), zz = z.dot(z);
        return !(volume * volume > 1e-12 * xx * yy * zz && std::min({xx, yy, zz}) > 1e-20 &&
                 std::isfinite(double(m[12]) + m[13] + m[14]));
    }
    // The flattened uses, and the faces of an item that has no other.
    [[gnu::noinline, gnu::cold]] void drop_flattened_uses(NgeomRoot &root) {
        const std::vector<ItemUse> all = uses_;
        if (!std::erase_if(uses_, [](const ItemUse &u) { return flattens(u.matrix); }))
            return;
        lose(0, "a body flattened by its placement");
        if (uses_.empty()) {
            clear_body(root);
            return;
        }
        std::set<long> kept;
        for (const ItemUse &u : uses_)
            kept.insert(u.id);
        std::vector<std::shared_ptr<FaceSurfaceN>> faces;
        std::vector<ShellN> shells;
        const auto first_from = [&](size_t from) {
            return std::lower_bound(root.shells.begin(), root.shells.end(), from,
                                    [](const ShellN &s, size_t at) { return s.first < at; });
        };
        for (const ItemUse &u : all)
            if (kept.count(u.id)) {
                for (auto s = first_from(u.from), end = first_from(u.from + u.count); s != end; ++s)
                    shells.push_back({s->kind, faces.size() + s->first - u.from, s->count, s->called});
                faces.insert(faces.end(), root.faces.begin() + u.from, root.faces.begin() + u.from + u.count);
            }
        root.faces = std::move(faces);
        root.shells = std::move(shells);
    }
    [[gnu::noinline, gnu::cold]] void drop_flattened(NgeomRoot &root) {
        if (!std::erase_if(root.transforms, flattens))
            return;
        lose(0, "a body flattened by its placement");
        if (root.transforms.empty())
            clear_body(root);
    }
    // How the openings of a body with mapped items of its own are cut. Through: `back` takes a cutter to the frame
    // the body is in. Joined: the copies are placed and joined first, as each opening is somewhere else in each.
    struct HostFrame {
        enum Kind { Plain, Through, Joined, Lost } kind = Plain;
        Mat4 back = {1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1};
    };
    [[gnu::noinline, gnu::cold]] HostFrame host_frame(long pid, const SolidItemN &base,
                                                      const std::vector<std::array<float, 16>> &placements,
                                                      SolidItemN &acc) {
        HostFrame h;
        if (placements.size() > 1 && !take_copies(pid, pid, base, placements.size())) {
            h.kind = HostFrame::Lost;
        } else if (placements.size() > 1) {
            h.kind = join_copies(base, placements, acc) ? HostFrame::Joined : HostFrame::Lost;
            if (h.kind == HostFrame::Lost)
                lose(pid, "the openings of a body of faces placed several times");
        } else {
            h.kind = HostFrame::Through;
            h.back = solid_transform::inverse(solid_transform::widen(placements[0]));
        }
        return h;
    }
    // A solid to take out of the host, and whether its opening asks for what is counted for all openings.
    struct Cut {
        SolidItemN cutter;
        bool asks = false;
        TurnedLoops loops;
        long once = 0; // the solid it placed without asking; another opening may ask for a copy of it later
    };
    // The openings have limits of their own: one that is over leaves the body as it is.
    void begin_openings() {
        in_openings_ = true;
        corners_.clear();
        corners_over_ = mapped_over_ = false;
        nested_mapped_ = asked_ = 0;
        copied_ = copied_uncut_ = copied_corners_ = 0;
        asking_.clear();
        placed_once_.clear();
    }
    // Whether the openings together ask for too much. None that asks for any of it is cut then, so that it doesn't
    // depend on the order of the openings which are.
    bool openings_over() const {
        return corners_over_ || mapped_over_ || copies_over();
    }
    bool copies_over() const {
        return copied_ > limits::MAX_COPIED_SOLIDS || copied_uncut_ > limits::MAX_NESTED_CUTTERS ||
               copied_corners_ > limits::MAX_REPEATED_CORNERS;
    }
    // The solids of an opening's item, as one. `once`: the one it placed without asking for a copy. False when there
    // are none, or not all of them can be made.
    [[gnu::noinline, gnu::cold]] bool cut_mapped_opening(long opid, long item, const Mat4 &rel, const HostFrame &host,
                                                         SolidItemN &cutter, long &once) {
        std::vector<PlacedItem> solids;
        const size_t before = loss_.calls, limits_told = over_calls_;
        place_items(item, solid_transform::multiply(host.back, rel), solids);
        if (over_calls_ != limits_told)
            return false;
        if (solids.empty()) // nothing in it is a body
            lose_unless(before, item);
        std::vector<SolidItemN> cutters;
        std::map<long, SolidItemN> known;
        for (const PlacedItem &s : solids) {
            if (openings_over() && asking_.count(s.id))
                return false;
            const size_t told = loss_.calls;
            const auto [it, fresh] = known.try_emplace(s.id);
            if (fresh)
                it->second = resolve_solid_item(s.id);
            const SolidItemN &cut = it->second;
            SolidItemN placed;
            if (over_calls_ != limits_told)
                return false;
            // The first use of an uncut solid is no copy. If there is another one, both count.
            if (solids.size() == 1 && !cut.boolean && !asking_.count(s.id) && placed_once_.insert(s.id).second)
                once = s.id;
            else if (!take_copies(opid, s.id, cut, 1 + placed_once_.erase(s.id)))
                return false;
            if (!solid_ok(cut)) {
                if (fresh)
                    lose_unless(told, s.id);
            } else if (solid_transform::transform(cut, s.matrix, placed)) {
                cutters.push_back(std::move(placed));
            } else {
                const bool flat = ifc_transform::split(s.matrix).fit == ifc_transform::Fit::Degenerate;
                lose(opid, flat ? "an opening flattened by its placement" : "an opening made of faces");
            }
        }
        if (cutters.empty())
            return false;
        cutter = join(std::move(cutters));
        return true;
    }
    // Count `n` copies of the solid `of` that the openings of the product take. False if they have too many solids.
    bool take_copies(long id, long of, const SolidItemN &it, size_t n) {
        ++asked_;
        asking_.insert(of);
        if (openings_over())
            return false;
        uint64_t solids = 1, corners = 0;
        const auto leaf = [&](const SolidItemN &one) { return corners += corners_of(one), 0; };
        if (it.boolean)
            ngeom::fold_boolean(*it.boolean, leaf, [&](const BooleanN &, int, int) { return ++solids, 0; });
        else
            leaf(it);
        // No more than that of each is needed to be over, and the products stay far below 64 bits.
        const uint64_t times = std::min<uint64_t>(n, limits::MAX_PLACES);
        (it.boolean ? copied_ : copied_uncut_) += times * std::min<uint64_t>(solids, limits::MAX_PLACES);
        copied_corners_ += times * std::min<uint64_t>(corners, limits::MAX_PLACES);
        if (copies_over())
            lose_over(id, "too many copies of solids for openings");
        return !copies_over();
    }
    // What a copy of a solid that is no boolean has of its own: the corners of its section, and the stations of a path.
    // None for a body made of faces, which can't be copied.
    static uint64_t corners_of(const SolidItemN &it) {
        const FaceSurfaceN *section = it.extrusion ? it.extrusion->profile.get()
                                      : it.revolve ? it.revolve->profile.get()
                                      : it.sweep   ? it.sweep->profile.get()
                                                   : nullptr;
        uint64_t n = it.sweep ? it.sweep->origin.size() : 0;
        if (section)
            for (const FaceBoundN &b : section->bounds)
                n += b.loop ? b.loop->edges.size() + b.loop->polygon.size() : 0;
        return n;
    }
    // An item of an opening, and where the mapped items round it place it.
    struct PlacedItem {
        long id = 0;
        Mat4 matrix{};
    };
    // `id` itself, or the items a mapped item stands for, through any number of them.
    void place_items(long id, const Mat4 &m, std::vector<PlacedItem> &out) {
        const Instance *in = inst(id);
        if (!in || !iequals(in->type, "IFCMAPPEDITEM")) {
            if (mapped_path_.empty() || !in || !(is_annotation_type(in->type) || is_curve_type(in->type)))
                out.push_back({id, m});
            return;
        }
        const adacpp::step::RecordPath::Step on(path_, id);
        if (!on) {
            lose(id, MAPS_ITSELF);
            return;
        }
        const Instance *rm = inst(ref_arg(*in, 0));
        const Instance *sr = rm && rm->args.size() > 1 ? inst(ref_arg(*rm, 1)) : nullptr;
        if (!sr || sr->args.size() < 4 || !sr->args[3].is_list() || sr->args[3].items.empty()) {
            lose_unreadable(id);
            return;
        }
        if (!enter_mapped(id, out.size() >= limits::MAX_NESTED_CUTTERS))
            return;
        const Mat4 placed = solid_transform::multiply(m, solid_transform::widen(item_matrix(*in)));
        const size_t limits_told = over_calls_;
        for (const Value &it : sr->args[3].items)
            if (it.is_ref() && over_calls_ == limits_told)
                place_items(it.i, placed, out);
        mapped_path_.pop_back();
    }
    static SolidItemN combine(int op, SolidItemN a, SolidItemN b) {
        SolidItemN out;
        out.boolean = std::make_shared<BooleanN>();
        out.boolean->op = op;
        out.boolean->a = std::move(a);
        out.boolean->b = std::move(b);
        return out;
    }
    static SolidItemN join(std::vector<SolidItemN> solids) {
        for (; solids.size() > 1; solids.resize((solids.size() + 1) / 2)) // in pairs: a chain nests too deep
            for (size_t k = 0; k < solids.size(); k += 2)
                solids[k / 2] = k + 1 < solids.size() ? combine(1, std::move(solids[k]), std::move(solids[k + 1]))
                                                      : std::move(solids[k]);
        return std::move(solids[0]);
    }
    // The union of `it` under each of the matrices. False when it can't be placed.
    static bool join_copies(const SolidItemN &it, const std::vector<std::array<float, 16>> &placements,
                            SolidItemN &out) {
        std::vector<SolidItemN> copies(placements.size());
        for (size_t k = 0; k < copies.size(); ++k)
            if (!solid_transform::transform(it, solid_transform::widen(placements[k]), copies[k]))
                return false;
        out = join(std::move(copies));
        return true;
    }
    // A resolved root's geometry as a boolean operand (share the shared_ptrs — the caller replaces root).
    static SolidItemN root_to_solid(const NgeomRoot &r) {
        SolidItemN s;
        s.extrusion = r.extrusion;
        s.revolve = r.revolve;
        s.sweep = r.sweep;
        s.boolean = r.boolean;
        s.faces = r.faces;
        s.shells = r.shells;
        return s;
    }
    // The rep-item ids of an element's first 3D body (skips 2D FootPrint/Profile/… and Axis reps).
    std::vector<long> body_items(long pid) {
        std::vector<long> items;
        const Instance *p = inst(pid);
        if (!p)
            return items;
        const Instance *pds = inst(ref_arg(*p, 6));
        if (!pds || pds->args.size() < 3)
            return items;
        for (const Value &srref : pds->args[2].items) {
            const Instance *sr = inst(srref.i);
            if (!sr || sr->args.size() < 4)
                continue;
            std::string_view id = (sr->args.size() > 1 && sr->args[1].kind == adacpp::step::Kind::Str)
                                      ? sr->args[1].s
                                      : std::string_view{};
            if (id == "FootPrint" || id == "Annotation" || id == "Profile" || id == "Plan" || id == "Box" ||
                id == "Axis")
                continue;
            for (const Value &item : sr->args[3].items)
                if (item.is_ref())
                    items.push_back(item.i);
            if (!items.empty())
                break;
        }
        return items;
    }
    static bool is_identity(const std::array<float, 16> &M) {
        static const std::array<float, 16> I = {1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1};
        for (int i = 0; i < 16; ++i)
            if (std::abs(M[i] - I[i]) > 1e-9f)
                return false;
        return true;
    }
    // IfcAxis2Placement3D -> column-major glTF matrix.
    std::array<float, 16> axis2_mat(long id) {
        Frame f = axis2(id);
        return {(float) f.x.x, (float) f.x.y, (float) f.x.z, 0.0f, (float) f.y.x, (float) f.y.y, (float) f.y.z, 0.0f,
                (float) f.z.x, (float) f.z.y, (float) f.z.z, 0.0f, (float) f.o.x, (float) f.o.y, (float) f.o.z, 1.0f};
    }
    // Object placement -> world matrix. Handles the IfcLocalPlacement chain and IfcLinearPlacement
    // (IFC4x3 linear referencing along an alignment). Both recurse up PlacementRelTo (arg 0).
    std::array<float, 16> object_placement(long id, int depth = 0) {
        static const std::array<float, 16> I = {1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1};
        const Instance *in = inst(id);
        if (!in || depth > 64)
            return I;
        std::array<float, 16> rel = I;
        if (iequals(in->type, "IFCLOCALPLACEMENT")) {
            // (PlacementRelTo, RelativePlacement=IfcAxis2Placement3D)
            if (in->args.size() > 1 && in->args[1].is_ref())
                rel = axis2_mat(in->args[1].i);
        } else if (iequals(in->type, "IFCLINEARPLACEMENT")) {
            // (PlacementRelTo, RelativePlacement=IfcAxis2PlacementLinear, CartesianPosition=IfcAxis2Placement3D?).
            // Placing an object by distance-along-the-alignment needs to evaluate the basis curve; exporters
            // provide the equivalent cartesian frame in the optional CartesianPosition (arg 2) precisely so
            // readers that don't do linear referencing can still place the object. Prefer it — without it the
            // object collapsed to the origin (all geoms stacked at 0,0,0). Full IfcPointByDistanceExpression
            // evaluation (no CartesianPosition) is a follow-up; identity there keeps prior behaviour.
            if (in->args.size() > 2 && in->args[2].is_ref())
                rel = axis2_mat(in->args[2].i);
        } else {
            return I; // grid placement etc. — unhandled, keep identity
        }
        if (in->args.size() > 0 && in->args[0].is_ref())
            return mat_mul(object_placement(in->args[0].i, depth + 1), rel);
        return rel;
    }
};

} // namespace adacpp::ifc_read
