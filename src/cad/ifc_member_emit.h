// A structural MEMBER as IFC: the product a reader rebuilds a beam or a plate from, not only the
// solid it looks like.
//
// WHY THIS IS NOT THE GEOMETRY PATH. The NGEOM emitter (ifc_emit.h) writes what a product looks
// like -- an analytic solid inside an IfcBuildingElementProxy -- which is all a viewer needs and
// none of what a model reader needs: the class (IfcBeam, IfcPlate), the reference axis, the
// profile as a profile (its arcs, its name, the parameter set its writer attached to it), the
// half-spaces it is cut by as half-spaces, its material and its property sets. A reader handed
// the proxy can draw the member and cannot rebuild it. This emitter writes the member the way a
// model writer does, from a description of the member rather than of its solid -- so the file a
// native write produces is the file a model reader on either side (ifcopenshell or the native
// member scan) reads back into the same member.
//
// The same writer also carries what every product of a model writer has, whatever its body: the
// property and quantity sets, the material association and the presentation colour. The product
// writer (ifc_product_emit.h) uses those for products whose body is an NGEOM solid.
//
// Dep-free (stdlib only) so the embind/wasm writer can take it as-is. Without a schema table
// (set_schema) the product is one of six element classes written in the nine-attribute layout they
// share in IFC4 / IFC4X3; with one, any product class, attributes placed by the schema.
#pragma once

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <functional>
#include <map>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

#include "ifc_schema.h"
#include "ifc_transform.h"

namespace adacpp::ifc_member_emit {

namespace tf = adacpp::ifc_transform;

// A profile boundary, in the member scan's own form (ifc_reader.h MemberInfo::ProfileCurve).
struct Curve {
    std::string kind;                          //!< "polyline" | "indexed"
    std::vector<std::array<double, 3>> points; //!< profile frame, model units
    int dim = 2;
    std::vector<std::pair<bool, std::vector<int>>> segments; //!< (is_arc, 1-based indices)
    bool has_segments = false;
};

struct Profile {
    std::string kind = "curves"; //!< "curves" | "circle" | "circle_hollow" | "parametric"
    std::string name;
    bool has_name = false;
    Curve outer;
    std::vector<Curve> inners;
    double radius = 0.0, wall_thickness = 0.0;
    PropSets properties; //!< IfcProfileProperties sets (e.g. a writer's section parameters)
    //! "parametric": any IfcProfileDef class (IfcIShapeProfileDef, IfcRectangleHollowProfileDef, ...)
    //! with its attributes by name (needs a schema table).
    std::string ifc_class;
    std::map<std::string, Value> attributes;
    //! Profiles with the same key are written once and shared (a section used by many members).
    std::string key;
};

// A member's IfcMaterialProfileSetUsage: the member's material and profile as one IfcMaterialProfile
// in an IfcMaterialProfileSet -- how a model writer associates a beam with its material.
struct MaterialProfile {
    std::string name, description, category, set_name, set_description;
    bool has_name = false, has_description = false, has_category = false, has_set_name = false,
         has_set_description = false;
    bool has_priority = false;
    long long priority = 0;
    int cardinal_point = 0; //!< IfcCardinalPointReference (1..19); 0 = not stated
};

struct Cut {
    std::array<double, 3> origin{0, 0, 0}, normal{0, 0, 1}, xdir{1, 0, 0};
    bool has_xdir = false;
    bool agreement = true;
};

struct Material {
    std::string name, category, properties_name, guid;
    bool has_category = false;
    PropSet properties;
};

// One quantity of an IfcElementQuantity: kind is length | area | volume | count | weight | time |
// number (IFC4X3 only).
struct Quantity {
    std::string name, kind;
    double value = 0.0;
};
using QuantitySet = std::vector<Quantity>;
using QuantitySets = std::vector<std::pair<std::string, QuantitySet>>;

struct Member {
    std::string ifc_class = "IfcBeam";
    std::string guid, name, description, object_type;
    bool has_description = false, has_object_type = false;
    std::map<std::string, Value> attributes; //!< any further attribute by name (needs a schema)
    std::array<double, 16> placement{1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1}; //!< column-major
    long rel_to = -1;          //!< IfcObjectPlacement the placement is relative to; -1 = the writer's default
    long object_placement = 0; //!< an IfcObjectPlacement already written for it (then placement is unused)
    //! With object_placement: what that placement could not hold of the member's matrix (tf::split).
    tf::Mat4 rest{1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1};
    bool has_rest = false;
    bool has_axis = false;
    std::array<double, 3> axis_p1{0, 0, 0}, axis_p2{0, 0, 0};
    Profile profile;
    // The body: the profile "extrusion" (ext_dir, depth; tapered with end_profile), "sweep" along a
    // directrix with a fixed reference (IfcFixedReferenceSweptAreaSolid), or "revolve" about an
    // axis (IfcRevolvedAreaSolid). ext_origin/ext_axis/ext_ref are the solid's Position in each.
    std::string body = "extrusion";
    bool has_end_profile = false; //!< a tapered extrusion: the profile at the far end
    Profile end_profile;
    std::array<double, 3> ext_origin{0, 0, 0}, ext_axis{0, 0, 1}, ext_ref{1, 0, 0}, ext_dir{0, 0, 1};
    double depth = 0.0;
    Curve directrix;                 //!< sweep: 3D curve in Position coordinates
    bool has_directrix_node = false; //!< sweep: the directrix as an entity (an alignment's IfcGradientCurve ...)
    Value directrix_node;
    bool has_axis_node = false; //!< the 'Axis' representation's curve as an entity (a trimmed circle ...)
    Value axis_node;
    std::array<double, 3> fixed_reference{1, 0, 0};              //!< sweep
    std::array<double, 3> rev_origin{0, 0, 0}, rev_dir{0, 0, 1}; //!< revolve: axis in Position coordinates
    double angle = 0.0;                                          //!< revolve: radians
    std::vector<Cut> cuts;
    bool has_material = false;
    Material material;
    //! Associate the material through an IfcMaterialProfileSetUsage (with the body's profile)
    //! instead of the bare IfcMaterial.
    bool has_material_profile = false;
    MaterialProfile material_profile;
    PropSets psets;
    QuantitySets qsets;
    bool has_color = false;
    std::array<float, 4> color{0.5f, 0.5f, 0.5f, 1.0f};
};

// Writes members into an SPF DATA section through a caller-owned id allocator. Materials are
// shared by name: one IfcMaterial (and its property set) per name, one IfcRelAssociatesMaterial
// per material over every member that names it, written by finish().
class MemberWriter {
public:
    // `next_id` hands out fresh entity ids; `ctx` is the geometric representation context id;
    // `rel_to` the IfcLocalPlacement members are placed relative to (0 = none); `guid_of(n)` makes
    // a deterministic IfcGloballyUniqueId for the n-th generated relationship/set.
    template <class NextId, class GuidOf>
    MemberWriter(NextId next_id, GuidOf guid_of, long ctx, long rel_to)
        : next_id_(next_id), guid_of_(guid_of), ctx_(ctx), ctx_axis_(ctx), rel_to_(rel_to) {}

    // Write every product through the schema table (any class, named attributes) -- the model writer.
    // The schema the point lists are written for when there is no schema table (legacy path).
    void set_ifc4x3(bool ifc4x3) {
        ifc4x3_ = ifc4x3;
    }
    // The Body representation of the last member emit() wrote, as it is without the scale or mirror of its placement.
    long last_body_rep() const {
        return last_body_rep_;
    }
    void set_schema(const ifc_schema::Schema *schema, bool ifc4x3) {
        schema_ = schema;
        ifc4x3_ = ifc4x3;
    }
    // The IfcOwnerHistory every rooted entity written here references (0 = none, `$`).
    void set_owner_history(long id) {
        oh_ = id ? ref(id) : std::string("$");
    }
    void set_contexts(long body, long axis) {
        ctx_ = body;
        ctx_axis_ = axis;
    }
    const std::string &owner_history() const {
        return oh_;
    }
    const ifc_schema::Schema *schema() const {
        return schema_;
    }
    // A fresh generated GUID (relationships, sets).
    std::string next_guid() {
        return guid_of_(gseq_++);
    }

    // Whether emit() can write this class at all.
    bool writable_class(const std::string &cls) const {
        if (schema_) {
            const ifc_schema::EntityDef *e = schema_->find(cls);
            return e && !e->abstract && schema_->is_a(cls, "IfcProduct");
        }
        return member_class(cls);
    }

    // Emit one member; returns the product id, or 0 when the member is not writable as a member
    // (no profile curve, no depth) -- the caller then writes the product its other way.
    long emit(std::string &out, const Member &m) {
        if (!writable_class(m.ifc_class))
            return 0;
        if (m.body == "extrusion" ? m.depth <= 0.0
                                  : (m.body == "sweep" ? (!m.has_directrix_node && m.directrix.points.size() < 2)
                                                       : (m.body != "revolve" || !(std::fabs(m.angle) > 0.0))))
            return 0;
        tf::Split place{m.placement, m.rest, m.has_rest ? tf::Fit::Scaled : tf::Fit::Rigid};
        if (!m.object_placement)
            place = tf::split(m.placement);
        if (!place.holds_body())
            return 0;
        const bool rest = place.fit != tf::Fit::Rigid;
        long prof = shared_profile(out, m.profile);
        if (!prof)
            return 0;
        long end_prof = 0;
        if (m.has_end_profile) {
            end_prof = tapered_end(out, m.profile, prof, m.end_profile);
            if (!end_prof)
                return 0;
        }
        long pos = axis2(out, m.ext_origin, m.ext_axis, m.ext_ref);
        long body = 0;
        std::string rep_type = "SweptSolid";
        if (m.body == "sweep") {
            Curve d = m.directrix;
            d.dim = 3;
            long dc = m.has_directrix_node ? node(out, m.directrix_node) : curve(out, d);
            if (!dc)
                return 0;
            body = e(out, "IFCFIXEDREFERENCESWEPTAREASOLID(" + ref(prof) + "," + ref(pos) + "," + ref(dc) + ",$,$," +
                              ref(dir(out, m.fixed_reference)) + ")");
            rep_type = "AdvancedSweptSolid";
        } else if (m.body == "revolve") {
            long ap = e(out, "IFCCARTESIANPOINT(" + p3(m.rev_origin) + ")");
            long ax = e(out, "IFCAXIS1PLACEMENT(" + ref(ap) + "," + ref(dir(out, m.rev_dir)) + ")");
            body = e(out,
                     "IFCREVOLVEDAREASOLID(" + ref(prof) + "," + ref(pos) + "," + ref(ax) + "," + real(m.angle) + ")");
        } else if (end_prof) {
            body = e(out, "IFCEXTRUDEDAREASOLIDTAPERED(" + ref(prof) + "," + ref(pos) + "," + ref(dir(out, m.ext_dir)) +
                              "," + real(m.depth) + "," + ref(end_prof) + ")");
        } else {
            body = e(out, "IFCEXTRUDEDAREASOLID(" + ref(prof) + "," + ref(pos) + "," + ref(dir(out, m.ext_dir)) + "," +
                              real(m.depth) + ")");
        }
        if (m.has_color)
            style(out, body, m.color);
        long item = body;
        for (const Cut &c : m.cuts) {
            std::array<double, 3> x = c.has_xdir ? c.xdir : perpendicular(c.normal);
            long plane = e(out, "IFCPLANE(" + ref(axis2(out, c.origin, c.normal, x)) + ")");
            long hs = e(out, "IFCHALFSPACESOLID(" + ref(plane) + "," + (c.agreement ? ".T." : ".F.") + ")");
            item = e(out, "IFCBOOLEANCLIPPINGRESULT(.DIFFERENCE.," + ref(item) + "," + ref(hs) + ")");
        }
        std::vector<long> reps;
        if (m.has_axis_node)
            reps.push_back(axis_rep_node(out, m.axis_node, rest ? &place.rest : nullptr));
        else if (m.has_axis)
            reps.push_back(rest ? axis_rep(out, {tf::apply(place.rest, m.axis_p1), tf::apply(place.rest, m.axis_p2)})
                                : axis_rep(out, {m.axis_p1, m.axis_p2}));
        // 'Clipping' names what the items are; strict readers drop a body whose type says otherwise.
        reps.push_back(e(out, "IFCSHAPEREPRESENTATION(" + ref(ctx_) + ",'Body','" +
                                  (m.cuts.empty() ? rep_type : std::string("Clipping")) + "',(" + ref(item) + "))"));
        last_body_rep_ = reps.back();
        if (rest)
            reps.back() = mapped_rep(out, ctx_, "Body", last_body_rep_, place.rest);
        long pds = e(out, "IFCPRODUCTDEFINITIONSHAPE($,$," + refs(reps) + ")");
        long lp =
            m.object_placement ? m.object_placement : placement(out, place.rigid, m.rel_to < 0 ? rel_to_ : m.rel_to);
        long product = product_entity(out, m, lp, pds);
        // A material profile states the section's size: with a scaled body it would state a wrong one.
        attach(out, product, m, rest && tf::resizes(place.rest) ? 0 : prof);
        return product;
    }

    // A profile, written once per key (and its IfcProfileProperties with it).
    long shared_profile(std::string &out, const Profile &p) {
        if (!p.key.empty()) {
            auto it = profiles_.find(p.key);
            if (it != profiles_.end())
                return it->second;
        }
        long id = profile(out, p);
        if (!id)
            return 0;
        for (const auto &[set_name, props] : p.properties) {
            if (props.empty())
                continue;
            std::vector<long> ids = properties(out, props);
            if (!ids.empty())
                e(out, "IFCPROFILEPROPERTIES('" + text(set_name) + "',$," + refs(ids) + "," + ref(id) + ")");
        }
        if (!p.key.empty())
            profiles_[p.key] = id;
        return id;
    }

    // The far-end profile of a tapered extrusion. IFC (IfcTaperedSweptAreaProfiles) wants it to be
    // either of the start profile's own parametric type, or an IfcDerivedProfileDef of the start
    // profile. Arbitrary (curve) profiles whose end is the start scaled along x and y become that
    // derived profile; anything else is written as given (what model writers commonly state).
    long tapered_end(std::string &out, const Profile &start, long start_id, const Profile &end) {
        double sx = 1, sy = 1;
        if (start.kind == "curves" && end.kind == "curves" && scaled(start, end, sx, sy)) {
            long origin = e(out, "IFCCARTESIANPOINT((0.,0.))");
            long op = e(out, "IFCCARTESIANTRANSFORMATIONOPERATOR2DNONUNIFORM($,$," + ref(origin) + "," + real(sx) +
                                 "," + real(sy) + ")");
            const std::string name = end.has_name ? "'" + text(end.name) + "'" : std::string("$");
            return e(out, "IFCDERIVEDPROFILEDEF(.AREA.," + name + "," + ref(start_id) + "," + ref(op) + ",$)");
        }
        return shared_profile(out, end);
    }

    // The product entity itself (no body written here): the class, its attributes, its placement
    // and representation ids. With a schema any product class; without one the legacy layout.
    long product_entity(std::string &out, const Member &m, long lp, long pds) {
        if (!schema_)
            return e(out, upper(m.ifc_class) + "('" + text(m.guid) + "'," + oh_ + ",'" + text(m.name) + "'," +
                              opt_text(m.has_description, m.description) + "," +
                              opt_text(m.has_object_type, m.object_type) + "," + (lp ? ref(lp) : "$") + "," +
                              (pds ? ref(pds) : "$") + ",$,$)");
        using ifc_schema::Attr;
        ifc_schema::AttrMap a;
        for (const auto &[k, v] : m.attributes)
            a[k] = Attr::val(v);
        a["GlobalId"] = Attr::text(m.guid);
        if (oh_ != "$")
            a["OwnerHistory"] = Attr::literal(oh_);
        a["Name"] = Attr::text(m.name);
        if (m.has_description)
            a["Description"] = Attr::text(m.description);
        if (m.has_object_type)
            a["ObjectType"] = Attr::text(m.object_type);
        if (lp)
            a["ObjectPlacement"] = Attr::of(lp);
        if (pds)
            a["Representation"] = Attr::of(pds);
        const ifc_schema::NodeWriter nw = node_writer(out);
        return e(out, schema_->render(m.ifc_class, a, &nw));
    }

    // Property sets, quantity sets and the material of `product` (the description's own).
    // `prof` is the body's profile (0: none); with a material profile the material is associated
    // through an IfcMaterialProfileSetUsage of it.
    void attach(std::string &out, long product, const Member &m, long prof = 0) {
        attach_psets(out, product, m.psets);
        attach_qsets(out, product, m.qsets);
        if (m.has_material_profile && prof) {
            long mat = m.has_material && !m.material.name.empty() ? material(out, m.material) : 0;
            usage_users_[profile_set_usage(out, m.material_profile, mat, prof)].push_back(product);
        } else if (m.has_material && !m.material.name.empty()) {
            assign_material(out, m.material, product);
        }
    }

    // IfcMaterialProfile -> IfcMaterialProfileSet -> IfcMaterialProfileSetUsage, each written once
    // for the same material, profile and statement.
    long profile_set_usage(std::string &out, const MaterialProfile &mp, long mat, long prof) {
        auto opt = [](bool has, const std::string &s) { return has ? "'" + text(s) + "'" : std::string("$"); };
        const std::string set_key =
            std::to_string(mat) + "|" + std::to_string(prof) + "|" + opt(mp.has_name, mp.name) + "|" +
            opt(mp.has_description, mp.description) + "|" + opt(mp.has_category, mp.category) + "|" +
            (mp.has_priority ? std::to_string(mp.priority) : "$") + "|" + opt(mp.has_set_name, mp.set_name) + "|" +
            opt(mp.has_set_description, mp.set_description);
        long set = 0;
        auto it = profile_sets_.find(set_key);
        if (it != profile_sets_.end()) {
            set = it->second;
        } else {
            long p = e(out, "IFCMATERIALPROFILE(" + opt(mp.has_name, mp.name) + "," +
                                opt(mp.has_description, mp.description) + "," + (mat ? ref(mat) : "$") + "," +
                                ref(prof) + "," + (mp.has_priority ? std::to_string(mp.priority) : "$") + "," +
                                opt(mp.has_category, mp.category) + ")");
            set = e(out, "IFCMATERIALPROFILESET(" + opt(mp.has_set_name, mp.set_name) + "," +
                             opt(mp.has_set_description, mp.set_description) + ",(" + ref(p) + "),$)");
            profile_sets_[set_key] = set;
        }
        const std::string usage_key = std::to_string(set) + "|" + std::to_string(mp.cardinal_point);
        auto u = usages_.find(usage_key);
        if (u != usages_.end())
            return u->second;
        long usage = e(out, "IFCMATERIALPROFILESETUSAGE(" + ref(set) + "," +
                                (mp.cardinal_point > 0 ? std::to_string(mp.cardinal_point) : "$") + ",$)");
        usages_[usage_key] = usage;
        return usage;
    }

    void attach_psets(std::string &out, long object, const PropSets &sets) {
        for (const auto &[set_name, props] : sets) {
            long ps = property_set(out, set_name, props);
            if (ps)
                e(out, "IFCRELDEFINESBYPROPERTIES('" + next_guid() + "'," + oh_ + ",$,$,(" + ref(object) + ")," +
                           ref(ps) + ")");
        }
    }

    // An IfcPropertySet of `props`; 0 when nothing in it is writable (HasProperties is SET [1:?]).
    long property_set(std::string &out, const std::string &set_name, const PropSet &props) {
        if (props.empty())
            return 0;
        std::vector<long> ids = properties(out, props);
        if (ids.empty())
            return 0;
        return e(out, "IFCPROPERTYSET('" + next_guid() + "'," + oh_ + ",'" + text(set_name) + "',$," + refs(ids) + ")");
    }

    void attach_qsets(std::string &out, long object, const QuantitySets &sets) {
        for (const auto &[set_name, qs] : sets) {
            std::vector<long> ids;
            for (const Quantity &q : qs)
                ids.push_back(quantity(out, q));
            if (ids.empty())
                continue;
            long eq = e(out, "IFCELEMENTQUANTITY('" + next_guid() + "'," + oh_ + ",'" + text(set_name) + "',$,$," +
                                 refs(ids) + ")");
            e(out,
              "IFCRELDEFINESBYPROPERTIES('" + next_guid() + "'," + oh_ + ",$,$,(" + ref(object) + ")," + ref(eq) + ")");
        }
    }

    // An entity value (Value::Kind::Entity) and every entity it refers to; returns its id. Needs the
    // schema table (the model writer).
    long node(std::string &out, const Value &v) {
        if (!schema_)
            throw std::invalid_argument("native IFC writer: entity values need the model writer (model=)");
        if (v.kind != Value::Kind::Entity)
            throw std::invalid_argument("native IFC writer: expected an entity ({ifc_class, attributes})");
        ifc_schema::AttrMap a;
        for (const auto &[k, x] : v.fields)
            a[k] = ifc_schema::Attr::val(x);
        const ifc_schema::NodeWriter nw = node_writer(out);
        return e(out, schema_->render(v.s, a, &nw));
    }
    ifc_schema::NodeWriter node_writer(std::string &out) {
        return [this, &out](const Value &c) { return node(out, c); };
    }
    // An 'Axis' representation of one curve entity ('Curve3D', or 'Curve2D' for a 2D curve), mapped by `rest` if given.
    long axis_rep_node(std::string &out, const Value &curve, const tf::Mat4 *rest = nullptr) {
        long c = node(out, curve);
        long rep = e(out, "IFCSHAPEREPRESENTATION(" + ref(ctx_axis_) + ",'Axis','Curve3D',(" + ref(c) + "))");
        return rest ? mapped_rep(out, ctx_axis_, "Axis", rep, *rest) : rep;
    }
    // The IfcRepresentationMap of a representation (identity origin), one for each.
    long representation_map(std::string &out, long rep) {
        long &map = maps_[rep];
        if (!map) {
            long o = e(out, "IFCCARTESIANPOINT((0.,0.,0.))");
            long origin = e(out, "IFCAXIS2PLACEMENT3D(" + ref(o) + ",$,$)");
            map = e(out, "IFCREPRESENTATIONMAP(" + ref(origin) + "," + ref(rep) + ")");
        }
        return map;
    }
    // An IfcMappedItem of `rep` by `op`.
    template <class T> long mapped_item(std::string &out, long rep, const tf::Operator<T> &op) {
        const long map = representation_map(out, rep);
        const long target = tf::write_operator([&](const std::string &body) { return e(out, upper(body)); },
                                               [](T v) { return real((double) v); }, op);
        return e(out, "IFCMAPPEDITEM(" + ref(map) + "," + ref(target) + ")");
    }
    // `rep` as a representation that holds it once more, scaled or mirrored by `rest` (tf::split, Fit::Scaled). Only
    // the new representation goes to the product: a representation is used by a product or by a map, not by both.
    long mapped_rep(std::string &out, long ctx, const char *identifier, long rep, const tf::Mat4 &rest) {
        tf::Operator<double> op;
        if (!tf::operator_of(rest, op))
            throw std::invalid_argument("native IFC writer: no transformation operator holds this matrix");
        const long item = mapped_item(out, rep, op);
        return e(out, "IFCSHAPEREPRESENTATION(" + ref(ctx) + ",'" + identifier + "','MappedRepresentation',(" +
                          ref(item) + "))");
    }
    // A polyline / indexed curve (the member records' curve form) as its IFC curve; 0 if < 2 points.
    long curve_entity(std::string &out, const Curve &c) {
        return curve(out, c);
    }
    // The IfcMaterial of `mat` (written once per name), associated with nothing yet.
    long material_entity(std::string &out, const Material &mat) {
        return material(out, mat);
    }

    void assign_material(std::string &out, const Material &mat, long product) {
        material_users_[material(out, mat)].push_back(product);
    }

    // IfcStyledItem colouring `item` (alpha -> transparency).
    void style(std::string &out, long item, const std::array<float, 4> &c) {
        auto R = [](float v) { return real((double) v); };
        long col = e(out, "IFCCOLOURRGB($," + R(c[0]) + "," + R(c[1]) + "," + R(c[2]) + ")");
        long sh = e(out, "IFCSURFACESTYLESHADING(" + ref(col) + "," + R(1.0f - c[3]) + ")");
        long ss = e(out, "IFCSURFACESTYLE($,.BOTH.,(" + ref(sh) + "))");
        e(out, "IFCSTYLEDITEM(" + ref(item) + ",(" + ref(ss) + "),$)");
    }

    // An 'Axis' 'Curve3D' polyline representation through `pts` (>= 2).
    long axis_rep(std::string &out, const std::vector<std::array<double, 3>> &pts) {
        std::vector<long> ids;
        for (const auto &p : pts)
            ids.push_back(e(out, "IFCCARTESIANPOINT(" + p3(p) + ")"));
        long pl = e(out, "IFCPOLYLINE(" + refs(ids) + ")");
        return e(out, "IFCSHAPEREPRESENTATION(" + ref(ctx_axis_) + ",'Axis','Curve3D',(" + ref(pl) + "))");
    }

    // IfcLocalPlacement of the column-major matrix M relative to `rel_to` (0 = none). It holds a rotation and a move:
    // M is the rigid part of a tf::split.
    long placement(std::string &out, const std::array<double, 16> &M, long rel_to) {
        long place = axis2(out, {M[12], M[13], M[14]}, unit({M[8], M[9], M[10]}, {0, 0, 1}),
                           unit({M[0], M[1], M[2]}, {1, 0, 0}));
        return e(out, "IFCLOCALPLACEMENT(" + (rel_to ? ref(rel_to) : std::string("$")) + "," + ref(place) + ")");
    }

    // The material associations, one relationship per material over all its members.
    void finish(std::string &out) {
        for (const auto &[mat, users] : material_users_) {
            auto g = material_guid_.find(mat);
            const std::string guid = g != material_guid_.end() && !g->second.empty() ? g->second : next_guid();
            e(out,
              "IFCRELASSOCIATESMATERIAL('" + text(guid) + "'," + oh_ + ",$,$," + refs(users) + "," + ref(mat) + ")");
        }
        material_users_.clear();
        for (const auto &[usage, users] : usage_users_)
            e(out,
              "IFCRELASSOCIATESMATERIAL('" + next_guid() + "'," + oh_ + ",$,$," + refs(users) + "," + ref(usage) + ")");
        usage_users_.clear();
    }

    long entity(std::string &out, const std::string &body) {
        return e(out, body);
    }
    static std::string ref(long id) {
        return "#" + std::to_string(id);
    }
    static std::string refs(const std::vector<long> &ids) {
        std::string s = "(";
        for (size_t i = 0; i < ids.size(); ++i)
            s += (i ? ",#" : "#") + std::to_string(ids[i]);
        return s + ")";
    }
    static std::string p3(const std::array<double, 3> &p) {
        return "(" + real(p[0]) + "," + real(p[1]) + "," + real(p[2]) + ")";
    }

private:
    std::function<long()> next_id_;
    std::function<std::string(uint64_t)> guid_of_;
    long ctx_, ctx_axis_, rel_to_;
    const ifc_schema::Schema *schema_ = nullptr;
    bool ifc4x3_ = true;
    long last_body_rep_ = 0;
    std::string oh_ = "$";
    uint64_t gseq_ = 0;
    std::map<std::string, long> materials_;
    std::map<long, std::string> material_guid_;
    std::map<long, std::vector<long>> material_users_;
    std::map<std::string, long> profiles_, profile_sets_, usages_;
    std::map<long, long> maps_; //!< representation -> its IfcRepresentationMap
    std::map<long, std::vector<long>> usage_users_;

    // Whether `end` is `start` scaled by (sx, sy) > 0 about the profile origin: the same curves,
    // point for point (arcs only under a uniform scale, which keeps them circular).
    static bool scaled(const Profile &start, const Profile &end, double &sx, double &sy) {
        if (start.inners.size() != end.inners.size())
            return false;
        std::vector<std::pair<const Curve *, const Curve *>> pairs{{&start.outer, &end.outer}};
        for (size_t i = 0; i < start.inners.size(); ++i)
            pairs.push_back({&start.inners[i], &end.inners[i]});
        double mx0 = 0, my0 = 0, mx1 = 0, my1 = 0;
        bool arcs = false;
        for (const auto &[a, b] : pairs) {
            if (a->kind != b->kind || a->points.size() != b->points.size() || a->points.size() < 2 ||
                a->segments != b->segments)
                return false;
            for (const auto &s : a->segments)
                arcs = arcs || s.first;
            for (size_t k = 0; k < a->points.size(); ++k) {
                mx0 = std::max(mx0, std::fabs(a->points[k][0]));
                my0 = std::max(my0, std::fabs(a->points[k][1]));
                mx1 = std::max(mx1, std::fabs(b->points[k][0]));
                my1 = std::max(my1, std::fabs(b->points[k][1]));
            }
        }
        if (!(mx0 > 0 && my0 > 0 && mx1 > 0 && my1 > 0))
            return false;
        sx = mx1 / mx0;
        sy = my1 / my0;
        const double tol = 1e-9 * std::max({1.0, mx0, my0, mx1, my1});
        if (arcs && std::fabs(sx - sy) > tol)
            return false;
        for (const auto &[a, b] : pairs)
            for (size_t k = 0; k < a->points.size(); ++k)
                if (std::fabs(b->points[k][0] - sx * a->points[k][0]) > tol ||
                    std::fabs(b->points[k][1] - sy * a->points[k][1]) > tol)
                    return false;
        return true;
    }

    long e(std::string &out, const std::string &body) {
        long id = next_id_();
        out += "#" + std::to_string(id) + "=" + body + ";\n";
        return id;
    }
    // The element classes written without a schema table: each has the same nine attributes in
    // IFC4 and IFC4X3 (GlobalId .. PredefinedType), which is the layout product_entity() writes.
    static bool member_class(const std::string &cls) {
        static const char *ok[] = {"IFCBEAM",  "IFCCOLUMN", "IFCMEMBER",
                                   "IFCPLATE", "IFCSLAB",   "IFCBUILDINGELEMENTPROXY"};
        const std::string u = upper(cls);
        for (const char *k : ok)
            if (u == k)
                return true;
        return false;
    }
    static std::string opt_text(bool has, const std::string &s) {
        return has ? "'" + text(s) + "'" : std::string("$");
    }
    static std::array<double, 3> unit(const std::array<double, 3> &v, const std::array<double, 3> &fallback) {
        double l = std::sqrt(v[0] * v[0] + v[1] * v[1] + v[2] * v[2]);
        return l > 1e-12 ? std::array<double, 3>{v[0] / l, v[1] / l, v[2] / l} : fallback;
    }
    static std::array<double, 3> perpendicular(const std::array<double, 3> &n) {
        // Any unit vector square to n: the plane's own x is not part of a half-space.
        std::array<double, 3> a =
            std::abs(n[0]) < 0.9 ? std::array<double, 3>{1, 0, 0} : std::array<double, 3>{0, 1, 0};
        double d = a[0] * n[0] + a[1] * n[1] + a[2] * n[2];
        std::array<double, 3> x{a[0] - d * n[0], a[1] - d * n[1], a[2] - d * n[2]};
        double l = std::sqrt(x[0] * x[0] + x[1] * x[1] + x[2] * x[2]);
        return l > 0 ? std::array<double, 3>{x[0] / l, x[1] / l, x[2] / l} : std::array<double, 3>{1, 0, 0};
    }
    long dir(std::string &out, const std::array<double, 3> &v) {
        return e(out, "IFCDIRECTION(" + p3(v) + ")");
    }
    long axis2(std::string &out, const std::array<double, 3> &o, const std::array<double, 3> &z,
               const std::array<double, 3> &x) {
        long loc = e(out, "IFCCARTESIANPOINT(" + p3(o) + ")");
        return e(out, "IFCAXIS2PLACEMENT3D(" + ref(loc) + "," + ref(dir(out, z)) + "," + ref(dir(out, x)) + ")");
    }

    long curve(std::string &out, const Curve &c) {
        if (c.points.size() < 2)
            return 0;
        const bool three = c.dim == 3;
        auto coords = [&](const std::array<double, 3> &p) {
            return "(" + real(p[0]) + "," + real(p[1]) + (three ? "," + real(p[2]) : std::string()) + ")";
        };
        if (c.kind == "polyline") {
            std::vector<long> ids;
            for (const auto &p : c.points)
                ids.push_back(e(out, "IFCCARTESIANPOINT(" + coords(p) + ")"));
            return e(out, "IFCPOLYLINE(" + refs(ids) + ")");
        }
        if (c.kind != "indexed")
            return 0;
        std::string list = "(";
        for (size_t i = 0; i < c.points.size(); ++i)
            list += (i ? "," : "") + coords(c.points[i]);
        list += ")";
        long pl = e(out, std::string(three ? "IFCCARTESIANPOINTLIST3D(" : "IFCCARTESIANPOINTLIST2D(") + list +
                             (ifc4x3_ ? ",$)" : ")")); // TagList is IFC4X3's
        std::string segs = "$";
        if (c.has_segments) {
            segs = "(";
            for (size_t i = 0; i < c.segments.size(); ++i) {
                const auto &[arc, ix] = c.segments[i];
                if (i)
                    segs += ",";
                segs += arc ? "IFCARCINDEX((" : "IFCLINEINDEX((";
                for (size_t k = 0; k < ix.size(); ++k)
                    segs += (k ? "," : "") + std::to_string(ix[k]);
                segs += "))";
            }
            segs += ")";
        }
        return e(out, "IFCINDEXEDPOLYCURVE(" + ref(pl) + "," + segs + ",.F.)");
    }

    long profile(std::string &out, const Profile &p) {
        const std::string name = p.has_name ? "'" + text(p.name) + "'" : std::string("$");
        if (p.kind == "parametric") {
            if (!schema_)
                return 0; // only the model writer knows the profile classes' layouts
            if (!schema_->is_a(p.ifc_class, "IfcProfileDef"))
                throw std::invalid_argument("native IFC writer: profile class '" + p.ifc_class +
                                            "' is not an IfcProfileDef");
            ifc_schema::AttrMap a;
            for (const auto &[k, v] : p.attributes)
                a[k] = ifc_schema::Attr::val(v);
            if (!a.count("ProfileType"))
                a["ProfileType"] = ifc_schema::Attr::text("AREA");
            if (p.has_name)
                a["ProfileName"] = ifc_schema::Attr::text(p.name);
            const ifc_schema::NodeWriter nw = node_writer(out);
            return e(out, schema_->render(p.ifc_class, a, &nw));
        }
        if (p.kind == "circle")
            return p.radius > 0 ? e(out, "IFCCIRCLEPROFILEDEF(.AREA.," + name + ",$," + real(p.radius) + ")") : 0;
        if (p.kind == "circle_hollow")
            return p.radius > 0 && p.wall_thickness > 0
                       ? e(out, "IFCCIRCLEHOLLOWPROFILEDEF(.AREA.," + name + ",$," + real(p.radius) + "," +
                                    real(p.wall_thickness) + ")")
                       : 0;
        long outer = curve(out, p.outer);
        if (!outer)
            return 0;
        std::vector<long> inner;
        for (const Curve &c : p.inners)
            if (long id = curve(out, c))
                inner.push_back(id);
        if (inner.empty())
            return e(out, "IFCARBITRARYCLOSEDPROFILEDEF(.AREA.," + name + "," + ref(outer) + ")");
        return e(out, "IFCARBITRARYPROFILEDEFWITHVOIDS(.AREA.," + name + "," + ref(outer) + "," + refs(inner) + ")");
    }

    static std::string value(const Value &v) {
        using K = Value::Kind;
        auto typed = [&](const char *by_kind, const std::string &lit) {
            return (v.ifc_type.empty() ? std::string(by_kind) : upper(v.ifc_type)) + "(" + lit + ")";
        };
        switch (v.kind) {
        case K::Real:
            return typed("IFCREAL", real(v.d));
        case K::Int:
            return typed("IFCINTEGER", std::to_string(v.i));
        case K::Bool:
            return typed("IFCBOOLEAN", v.b ? ".T." : ".F.");
        case K::Text:
            return typed("IFCTEXT", "'" + text(v.s) + "'");
        default:
            return "IFCTEXT('')"; // what adapy's own writer states for a value it has none of
        }
    }

    // A value as text, for a list whose items are not all of one kind.
    static std::string as_text(const Value &v) {
        using K = Value::Kind;
        switch (v.kind) {
        case K::Real:
            return real(v.d);
        case K::Int:
            return std::to_string(v.i);
        case K::Bool:
            return v.b ? "True" : "False";
        case K::Text:
            return v.s;
        case K::List: {
            std::string s = "[";
            for (size_t i = 0; i < v.items.size(); ++i)
                s += (i ? ", " : "") + as_text(v.items[i]);
            return s + "]";
        }
        default:
            return "";
        }
    }

    // A list's items as IfcValues of ONE type (IfcPropertyListValue's values must agree): integers
    // with reals are all reals; any other mix, or a nested list, is all text.
    static std::string list_items(const Value &v) {
        using K = Value::Kind;
        bool any_real = false, any_int = false, other = false;
        K first = v.items.front().kind;
        for (const Value &x : v.items) {
            any_real = any_real || x.kind == K::Real;
            any_int = any_int || x.kind == K::Int;
            other = other || x.kind != first;
        }
        const bool numeric_mix = other && any_real && any_int;
        if (numeric_mix)
            for (const Value &x : v.items)
                if (x.kind != K::Real && x.kind != K::Int)
                    return list_as_text(v);
        bool nested = false;
        for (const Value &x : v.items)
            nested = nested || x.kind == K::List || x.kind == K::Map || x.kind == K::None;
        if ((other && !numeric_mix) || nested)
            return list_as_text(v);
        std::string items = "(";
        for (size_t i = 0; i < v.items.size(); ++i) {
            Value x = v.items[i];
            if (numeric_mix && x.kind == K::Int) {
                x.kind = K::Real;
                x.d = (double) x.i;
            }
            items += (i ? "," : "") + value(x);
        }
        return items + ")";
    }
    static std::string list_as_text(const Value &v) {
        std::string items = "(";
        for (size_t i = 0; i < v.items.size(); ++i)
            items += (i ? "," : "") + std::string("IFCTEXT('") + text(as_text(v.items[i])) + "')";
        return items + ")";
    }

public:
    std::vector<long> properties(std::string &out, const PropSet &props) {
        std::vector<long> ids;
        for (const auto &[name, v] : props) {
            if (v.kind == Value::Kind::Map) {
                // A nested set of properties: IfcComplexProperty (UsageName is mandatory: its name).
                std::vector<long> sub = properties(out, v.fields);
                if (sub.empty())
                    continue; // HasProperties is SET [1:?]
                ids.push_back(
                    e(out, "IFCCOMPLEXPROPERTY('" + text(name) + "',$,'" + text(name) + "'," + refs(sub) + ")"));
            } else if (v.kind == Value::Kind::List) {
                ids.push_back(e(out, "IFCPROPERTYLISTVALUE('" + text(name) + "',$," +
                                         (v.items.empty() ? std::string("$") : list_items(v)) + ",$)"));
            } else {
                ids.push_back(e(out, "IFCPROPERTYSINGLEVALUE('" + text(name) + "',$," + value(v) + ",$)"));
            }
        }
        return ids;
    }

private:
    long quantity(std::string &out, const Quantity &q) {
        static const std::map<std::string, std::string> kinds = {
            {"length", "IFCQUANTITYLENGTH"}, {"area", "IFCQUANTITYAREA"},     {"volume", "IFCQUANTITYVOLUME"},
            {"count", "IFCQUANTITYCOUNT"},   {"weight", "IFCQUANTITYWEIGHT"}, {"time", "IFCQUANTITYTIME"},
            {"number", "IFCQUANTITYNUMBER"},
        };
        auto it = kinds.find(q.kind);
        if (it == kinds.end() || (q.kind == "number" && !ifc4x3_))
            throw std::invalid_argument("native IFC writer: quantity '" + q.name + "' has unknown kind '" + q.kind +
                                        "'" + (q.kind == "number" ? " in IFC4 (IfcQuantityNumber is IFC4X3)" : ""));
        return e(out, it->second + "('" + text(q.name) + "',$,$," + real(q.value) + ",$)");
    }

    long material(std::string &out, const Material &mat) {
        auto it = materials_.find(mat.name);
        if (it != materials_.end())
            return it->second;
        long id = e(out, "IFCMATERIAL('" + text(mat.name) + "',$," + opt_text(mat.has_category, mat.category) + ")");
        if (!mat.properties.empty()) {
            std::vector<long> ids = properties(out, mat.properties);
            const std::string set_name =
                mat.properties_name.empty() ? std::string("$") : "'" + text(mat.properties_name) + "'";
            if (!ids.empty())
                e(out, "IFCMATERIALPROPERTIES(" + set_name + ",$," + refs(ids) + "," + ref(id) + ")");
        }
        materials_[mat.name] = id;
        material_guid_[id] = mat.guid;
        return id;
    }
};

} // namespace adacpp::ifc_member_emit
