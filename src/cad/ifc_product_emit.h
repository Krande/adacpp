// A whole MODEL as IFC, the way a model writer states it: the project with its owner history and
// units, the spatial structure (site, building, storeys, spaces -- or any container class), every
// product as its own class with its caller's GUID, material, property and quantity sets, openings
// and ports, and the groups, systems, types and relationships between them.
//
// The record-stream writer (stream_ngeom_to_ifc with a `model`) drives this: the model description
// (project, owner history, containers, groups, types, relationships) is given up front, the
// products stream through one at a time (their bodies decoded NGEOM roots, or a member profile),
// and everything that refers across products is written by finish() once every GUID is known.
//
// Classes and attributes are the schema's (ifc_schema.h): any class, attributes by name. GUIDs are
// the caller's; the ones the writer has to make up (relationships, property sets) come from the
// project GUID and a counter, so two models with different project GUIDs never share one.
//
// Dep-free (stdlib + the dep-free emitters).
#pragma once

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <ctime>
#include <functional>
#include <map>
#include <random>
#include <set>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

#include "../geom/neutral/ngeom_decode.h"
#include "ifc_emit.h"
#include "ifc_member_emit.h"
#include "ifc_schema.h"
#include "length_unit.h"

namespace adacpp::ifc_product_emit {

namespace me = adacpp::ifc_member_emit;
namespace sc = adacpp::ifc_schema;
namespace tf = adacpp::ifc_transform;
using Mat4 = std::array<double, 16>; //!< column-major

inline Mat4 identity() {
    return {1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1};
}
inline Mat4 mul(const Mat4 &a, const Mat4 &b) {
    Mat4 r{};
    for (int c = 0; c < 4; ++c)
        for (int rr = 0; rr < 4; ++rr) {
            double s = 0;
            for (int k = 0; k < 4; ++k)
                s += a[k * 4 + rr] * b[c * 4 + k];
            r[c * 4 + rr] = s;
        }
    return r;
}
// Inverse of an affine matrix (bottom row 0 0 0 1).
inline Mat4 inverse(const Mat4 &m) {
    const double a = m[0], b = m[4], c = m[8], d = m[1], e = m[5], f = m[9], g = m[2], h = m[6], i = m[10];
    const double A = e * i - f * h, B = -(d * i - f * g), C = d * h - e * g;
    const double det = a * A + b * B + c * C;
    if (std::fabs(det) < 1e-300)
        return identity();
    const double inv[9] = {A / det, -(b * i - c * h) / det, (b * f - c * e) / det,
                           B / det, (a * i - c * g) / det,  -(a * f - c * d) / det,
                           C / det, -(a * h - b * g) / det, (a * e - b * d) / det};
    // inv is row-major [r][c]
    Mat4 r = identity();
    for (int rr = 0; rr < 3; ++rr)
        for (int cc = 0; cc < 3; ++cc)
            r[cc * 4 + rr] = inv[rr * 3 + cc];
    for (int rr = 0; rr < 3; ++rr)
        r[12 + rr] = -(r[rr] * m[12] + r[4 + rr] * m[13] + r[8 + rr] * m[14]);
    return r;
}

// -- GUIDs ----------------------------------------------------------------------------------------

inline bool valid_guid(const std::string &g) {
    static const std::string B = "0123456789ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz_$";
    if (g.size() != 22)
        return false;
    for (size_t i = 0; i < g.size(); ++i) {
        size_t p = B.find(g[i]);
        if (p == std::string::npos || (i == 0 && p > 3))
            return false;
    }
    return true;
}

// 128 bits as an IfcGloballyUniqueId: 22 base64 digits, the first holding the top 2 bits.
inline std::string guid_of_bits(uint64_t hi, uint64_t lo) {
    static const char *B = "0123456789ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz_$";
    std::string s(22, '0');
    for (int k = 21; k >= 0; --k) {
        unsigned bits = (k == 0) ? 2u : 6u;
        unsigned v = (unsigned) (lo & ((1u << bits) - 1u));
        lo = (lo >> bits) | (hi << (64 - bits));
        hi >>= bits;
        s[k] = B[v];
    }
    return s;
}

inline uint64_t splitmix(uint64_t x) {
    x += 0x9E3779B97F4A7C15ull;
    x = (x ^ (x >> 30)) * 0xBF58476D1CE4E5B9ull;
    x = (x ^ (x >> 27)) * 0x94D049BB133111EBull;
    return x ^ (x >> 31);
}
inline uint64_t fnv1a(const std::string &s, uint64_t h) {
    for (unsigned char c : s) {
        h ^= c;
        h *= 0x100000001B3ull;
    }
    return h;
}

// The GUIDs a writer makes up: a counter mixed with a 128-bit seed taken from the project GUID.
class GuidGen {
public:
    explicit GuidGen(const std::string &seed)
        : a_(splitmix(fnv1a(seed, 0xCBF29CE484222325ull))), b_(splitmix(fnv1a(seed, 0x84222325CBF29CE4ull))) {}
    std::string next() {
        ++n_;
        return guid_of_bits(splitmix(a_ ^ splitmix(n_)), splitmix(b_ + n_ * 0xD1B54A32D192ED03ull));
    }
    static std::string random() {
        std::random_device rd;
        uint64_t hi = ((uint64_t) rd() << 32) ^ rd(), lo = ((uint64_t) rd() << 32) ^ rd();
        return guid_of_bits(splitmix(hi ^ (uint64_t) std::time(nullptr)), splitmix(lo));
    }

private:
    uint64_t a_, b_, n_ = 0;
};

// -- the description ------------------------------------------------------------------------------

// Any rooted object: a container, a product, a port, an opening, a group, a type.
struct Obj {
    std::string ifc_class, guid, name;
    bool has_name = false;
    std::map<std::string, me::Value> attributes; //!< by schema attribute name
    //! description / object_type / tag / long_name / predefined_type: written where the class has them
    std::map<std::string, me::Value> soft;
    bool has_placement = false;
    Mat4 placement = identity(); //!< world
    std::string parent;          //!< container guid
    me::PropSets psets;
    me::QuantitySets qsets;
    std::vector<Obj> ports;
};

struct Opening {
    Obj obj;          //!< ifc_class IfcOpeningElement by default; placement = world
    std::string blob; //!< NGEOM bytes of the opening's solid (in its placement's frame)
};

// One representation item of a product body given as such (level 3): a CSG primitive
// ("block", "cylinder", "cone", "sphere", "pyramid": IfcBlock, IfcRightCircularCylinder,
// IfcRightCircularCone, IfcSphere, IfcRectangularPyramid at `position`) or a tessellated face set
// ("triangulated": IfcTriangulatedFaceSet, "polygonal": IfcPolygonalFaceSet; 0-based indices).
struct Item {
    std::string kind;
    std::array<double, 3> origin{0, 0, 0}, axis{0, 0, 1}, ref{1, 0, 0};
    std::map<std::string, double> dims; //!< x_length, y_length, z_length, height, radius, bottom_radius
    std::vector<std::array<double, 3>> coordinates;
    std::vector<std::vector<int>> faces;                    //!< triangles, or polygon outer loops
    std::vector<std::vector<std::vector<int>>> inner_faces; //!< polygonal: per face, its holes
    bool has_closed = false, closed = false;
    bool has_color = false;
    std::array<float, 4> color{0.5f, 0.5f, 0.5f, 1.0f};
    //! level 4: "entity": any representation item as an entity value (`entity`), written as given in
    //! a representation of `rep_type` (default by class); "curve": a polyline / indexed curve
    //! (`curve`) as a 'Curve3D' item -- a wire-only body.
    me::Value entity;
    std::string rep_type;
    me::Curve curve;
};

// A mapped copy of another product's body (level 3): IfcMappedItem of an IfcRepresentationMap of the
// source's Body representation, by `transform` (column-major, in this product's frame).
struct MappedItem {
    std::string source; //!< guid of the product whose Body is mapped
    Mat4 transform = identity();
};

// A product record's description (the record's blob is decoded by the caller).
struct Product {
    Obj obj;
    bool has_member_body = false; //!< profile + extrusion / sweep / revolve: body written from the profile
    me::Member member;            //!< the profile body, cuts (and the legacy member fields)
    bool has_material = false;
    me::Material material;
    bool has_color = false;
    std::array<float, 4> color{0.5f, 0.5f, 0.5f, 1.0f};
    std::vector<std::array<double, 3>> axis; //!< product-local polyline ('Axis' representation)
    std::vector<Opening> openings;
    std::vector<Item> items;        //!< level 3: the body as CSG primitives / tessellated face sets
    std::vector<MappedItem> mapped; //!< level 3: the body as mapped copies of other products' bodies
    std::vector<me::Cut> cuts;      //!< level 4: half-space cuts of a body that is not a profile body
    bool has_axis_node = false;     //!< level 4: the 'Axis' curve as an entity (a trimmed circle ...)
    me::Value axis_node;
};

struct Group {
    Obj obj;
    std::vector<std::string> members, services;
    std::string assign_name;
    bool has_assign_name = false;
};

struct TypeObj {
    Obj obj;
    std::vector<std::string> objects;
};

struct Relation {
    std::string ifc_class, guid, name, description;
    bool has_name = false, has_description = false;
    std::map<std::string, me::Value> attributes; //!< references as guid text (lists for sets)
};

struct OwnerHistory {
    bool present = false;
    std::string person_id, family_name, given_name;
    std::vector<std::string> middle_names, prefix_titles, suffix_titles, roles;
    std::string org_id, org_name, org_description;
    std::string app_version = "0", app_full_name = "adacpp", app_identifier = "adacpp";
    std::string state = "READWRITE", change_action;
    long long creation_date = 0, last_modified_date = 0;
    bool has_last_modified = false;
};

struct FileHeader {
    std::string name, time_stamp, preprocessor = "adacpp", originating_system = "adacpp", authorization;
    std::vector<std::string> description, author, organization;
};

struct Model {
    Obj project;
    OwnerHistory owner_history;
    FileHeader file;
    std::vector<Obj> spatial;
    std::vector<Group> groups;
    std::vector<TypeObj> types;
    std::vector<Relation> relations;
    std::vector<me::Material> materials; //!< level 4: materials written whether or not anything uses them
};

// Something the writer could not write as described: reported (warning or error), never dropped.
struct Issue {
    std::string name, guid, reason;
};

// -- the writer -----------------------------------------------------------------------------------

class ModelWriter {
public:
    ModelWriter(const std::string &schema_name, double unit_scale, Model model)
        : schema_name_(schema_name), schema_(sc::Schema::get(schema_name)), unit_scale_(unit_scale),
          model_(std::move(model)), gen_(seed_guid()) {
        ifc4x3_ = me::upper(schema_name).rfind("IFC4X3", 0) == 0;
    }

    const sc::Schema &schema() const {
        return schema_;
    }
    bool ifc4x3() const {
        return ifc4x3_;
    }
    std::vector<Issue> &issues() {
        return issues_;
    }
    std::string next_guid() {
        return gen_.next();
    }
    long body_context() const {
        return ctx_body_;
    }
    long axis_context() const {
        return ctx_axis_;
    }
    long owner_history_id() const {
        return oh_;
    }

    // The SPF header section and the DATA block's head (ids 1..returned): project, owner history,
    // units, representation contexts. Entity ids continue from the returned id.
    long write_header(std::string &out) {
        long id = 0;
        auto E = [&](const std::string &body) {
            out += "#" + std::to_string(++id) + "=" + body + ";\n";
            return id;
        };
        auto strs = [](const std::vector<std::string> &v) {
            std::string s = "(";
            for (size_t i = 0; i < v.size(); ++i)
                s += (i ? ",'" : "'") + me::text(v[i]) + "'";
            return s + (v.empty() ? "'')" : ")");
        };
        const FileHeader &f = model_.file;
        out += "ISO-10303-21;\nHEADER;\nFILE_DESCRIPTION(" + strs(f.description) + ",'2;1');\n";
        out += "FILE_NAME('" + me::text(f.name) + "','" + me::text(f.time_stamp) + "'," + strs(f.author) + "," +
               strs(f.organization) + ",'" + me::text(f.preprocessor) + "','" + me::text(f.originating_system) + "','" +
               me::text(f.authorization) + "');\n";
        out += "FILE_SCHEMA(('" + schema_name_ + "'));\nENDSEC;\nDATA;\n";
        const long origin = E("IFCCARTESIANPOINT((0.,0.,0.))");
        const long world = E("IFCAXIS2PLACEMENT3D(#" + std::to_string(origin) + ",$,$)");
        ctx_ = E("IFCGEOMETRICREPRESENTATIONCONTEXT($,'Model',3,1.E-05,#" + std::to_string(world) + ",$)");
        ctx_body_ = E("IFCGEOMETRICREPRESENTATIONSUBCONTEXT('Body','Model',*,*,*,*,#" + std::to_string(ctx_) +
                      ",$,.MODEL_VIEW.,$)");
        ctx_axis_ = E("IFCGEOMETRICREPRESENTATIONSUBCONTEXT('Axis','Model',*,*,*,*,#" + std::to_string(ctx_) +
                      ",$,.GRAPH_VIEW.,$)");
        E("IFCGEOMETRICREPRESENTATIONSUBCONTEXT('Box','Model',*,*,*,*,#" + std::to_string(ctx_) + ",$,.MODEL_VIEW.,$)");
        const auto [lu, au, vu] = length_area_volume_units(E);
        const long pu = E("IFCSIUNIT(*,.PLANEANGLEUNIT.,$,.RADIAN.)");
        const long ua = E("IFCUNITASSIGNMENT((#" + std::to_string(lu) + ",#" + std::to_string(au) + ",#" +
                          std::to_string(vu) + ",#" + std::to_string(pu) + "))");
        const OwnerHistory &h = model_.owner_history;
        if (h.present) {
            std::vector<long> roles;
            for (const std::string &r : h.roles) {
                const std::string u = me::upper(r);
                const std::vector<std::string> *items = schema_.enum_items("IfcRoleEnum");
                bool known = items && std::find(items->begin(), items->end(), u) != items->end();
                roles.push_back(known ? E("IFCACTORROLE(." + u + ".,$,$)")
                                      : E("IFCACTORROLE(.USERDEFINED.,'" + me::text(r) + "',$)"));
            }
            auto opt = [](const std::string &s) { return s.empty() ? std::string("$") : "'" + me::text(s) + "'"; };
            auto optl = [&](const std::vector<std::string> &v) { return v.empty() ? std::string("$") : strs(v); };
            const long person =
                E("IFCPERSON(" + opt(h.person_id) + "," + opt(h.family_name) + "," + opt(h.given_name) + "," +
                  optl(h.middle_names) + "," + optl(h.prefix_titles) + "," + optl(h.suffix_titles) + "," +
                  (roles.empty() ? std::string("$") : me::MemberWriter::refs(roles)) + ",$)");
            const long org = E("IFCORGANIZATION(" + opt(h.org_id) + ",'" + me::text(h.org_name) + "'," +
                               opt(h.org_description) + ",$,$)");
            const long po =
                E("IFCPERSONANDORGANIZATION(#" + std::to_string(person) + ",#" + std::to_string(org) + ",$)");
            const long app = E("IFCAPPLICATION(#" + std::to_string(org) + ",'" + me::text(h.app_version) + "','" +
                               me::text(h.app_full_name) + "','" + me::text(h.app_identifier) + "')");
            auto item = [&](const char *en, const std::string &v) {
                const std::vector<std::string> *items = schema_.enum_items(en);
                const std::string u = me::upper(v);
                if (!items || std::find(items->begin(), items->end(), u) == items->end())
                    throw std::invalid_argument("native IFC writer: owner history: '" + v + "' is not an item of " +
                                                en);
                return "." + u + ".";
            };
            const std::string ca =
                h.change_action.empty() ? std::string("$") : item("IfcChangeActionEnum", h.change_action);
            const std::string st = item("IfcStateEnum", h.state);
            oh_ = E("IFCOWNERHISTORY(#" + std::to_string(po) + ",#" + std::to_string(app) + "," + st + "," + ca + "," +
                    (h.has_last_modified ? std::to_string(h.last_modified_date) : std::string("$")) + ",#" +
                    std::to_string(po) + ",#" + std::to_string(app) + "," + std::to_string(h.creation_date) + ")");
        }
        // The project.
        Obj p = model_.project;
        sc::AttrMap a = attrs_of(p);
        a["RepresentationContexts"] = sc::Attr::list({ctx_});
        a["UnitsInContext"] = sc::Attr::of(ua);
        project_ = E(schema_.render(p.ifc_class.empty() ? "IfcProject" : p.ifc_class, a));
        guid_ids_[project_guid_] = project_;
        return id;
    }

    // The containers (model["spatial"]), their property sets and ports. `mw` shares the id counter.
    void begin(std::string &out, me::MemberWriter &mw) {
        out_ = &out;
        mw.set_schema(&schema_, ifc4x3_);
        mw.set_owner_history(oh_);
        mw.set_contexts(ctx_body_, ctx_axis_);
        mw_ = &mw;
        for (const me::Material &mat : model_.materials)
            if (!mat.name.empty())
                mw.material_entity(out, mat);
        if (!model_.project.psets.empty())
            mw.attach_psets(out, project_, model_.project.psets);
        std::map<std::string, size_t> by_guid;
        for (size_t i = 0; i < model_.spatial.size(); ++i) {
            const Obj &o = model_.spatial[i];
            check_guid(o.guid, o.name.empty() ? o.ifc_class : o.name);
            if (!by_guid.emplace(o.guid, i).second)
                throw std::invalid_argument("native IFC writer: spatial guid '" + o.guid + "' is given twice");
        }
        std::vector<int> state(model_.spatial.size(), 0);
        std::function<void(size_t)> emit = [&](size_t i) {
            if (state[i] == 2)
                return;
            if (state[i] == 1)
                throw std::invalid_argument("native IFC writer: spatial parents form a cycle at '" +
                                            model_.spatial[i].guid + "'");
            state[i] = 1;
            const Obj &o = model_.spatial[i];
            if (!o.parent.empty() && o.parent != project_guid_) {
                auto it = by_guid.find(o.parent);
                if (it == by_guid.end())
                    throw std::invalid_argument("native IFC writer: spatial '" + o.name + "' has parent '" + o.parent +
                                                "', which is not in model['spatial']");
                emit(it->second);
            }
            container(out, o);
            state[i] = 2;
        };
        for (size_t i = 0; i < model_.spatial.size(); ++i)
            emit(i);
        if (!model_.spatial.empty())
            for (const Obj &o : model_.spatial)
                if (o.parent.empty() || o.parent == project_guid_) {
                    default_container_ = o.guid;
                    break;
                }
    }

    // One product: its body from `roots` (decoded NGEOM, in product-local coordinates) or from its
    // member profile; returns its id (0 if it could not be written: an Issue says why).
    long product(std::string &out, adacpp::ifc_emit::BrepEmitter &em, Product p,
                 const std::vector<adacpp::ngeom::NgeomRoot> &roots,
                 const std::vector<std::array<float, 16>> &transforms,
                 const std::vector<std::pair<int, std::string>> &path) {
        Obj &o = p.obj;
        if (o.ifc_class.empty())
            o.ifc_class = "IfcBuildingElementProxy";
        const std::string label = o.name.empty() ? o.guid : o.name;
        check_guid(o.guid, label);
        if (guid_ids_.count(o.guid))
            throw std::invalid_argument("native IFC writer: guid '" + o.guid + "' (" + label + ") is written twice");
        const sc::EntityDef &def = schema_.entity(o.ifc_class);
        if (!schema_.is_a(def.name, "IfcProduct"))
            throw std::invalid_argument("native IFC writer: '" + def.name + "' (" + label + ") is not a product");
        if (!o.has_placement && transforms.size() > 1)
            throw std::invalid_argument("native IFC writer: product '" + label +
                                        "' has several placements; a product with one GUID has one");
        Mat4 world = o.has_placement ? o.placement : identity();
        if (!o.has_placement && transforms.size() == 1)
            for (int k = 0; k < 16; ++k)
                world[k] = transforms[0][k];
        std::string parent = o.parent;
        if (parent.empty())
            parent = path.size() > 1 ? zone_for(path) : default_parent();
        Placed rel = placed_of(parent);
        const tf::Split place = tf::split(world);
        const Mat4 local = rel.lp ? mul(inverse(rel.world), place.rigid) : place.rigid;
        const bool has_body = p.has_member_body || !roots.empty() || !p.items.empty() || !p.mapped.empty();
        const bool body = has_body && place.holds_body();
        const bool rest = place.fit == tf::Fit::Scaled;
        if (has_body && !body) {
            issues_.push_back({label, o.guid, "its body is not written: its placement " + unheld(place)});
            refused_.insert(o.guid);
        } else if (!has_body && o.has_placement) {
            check_frame(place, label, o.guid);
        }

        long product = 0;
        if (body && p.has_member_body) {
            me::Member m = p.member;
            fill_member(m, p, o, local, rel.lp);
            m.object_placement = mw_->placement(out, local, rel.lp);
            m.rest = place.rest;
            m.has_rest = rest;
            placed_[o.guid] = {m.object_placement, place.rigid, world};
            if (rest && m.has_material_profile && tf::resizes(place.rest))
                issues_.push_back(
                    {label, o.guid, "its material profile is not written: the placement scales the section it states"});
            product = mw_->emit(out, m);
            if (product)
                body_rep_[o.guid] = mw_->last_body_rep();
            if (!product && roots.empty()) {
                issues_.push_back({label, o.guid, "its profile body is not writable"});
                product = product_without_body(out, p, o, local, place.rigid, world, rel.lp);
            }
        }
        if (!product) {
            std::vector<long> items;
            std::string rep_type;
            auto add = [&](long item, const std::string &rt) {
                items.push_back(item);
                rep_type = rep_type.empty() || rep_type == rt ? rt : std::string("SolidModel");
            };
            if (!body) {
                // no body given, or refused above
            } else if (!p.mapped.empty()) {
                for (const MappedItem &mi : p.mapped)
                    if (long id = mapped_item(out, mi, rest ? &place.rest : nullptr, label, o.guid))
                        add(id, "MappedRepresentation");
            } else if (!p.items.empty()) {
                for (const Item &it : p.items) {
                    std::string rt;
                    long id = item(out, it, label, rt);
                    if (it.has_color || p.has_color)
                        mw_->style(out, id, it.has_color ? it.color : p.color);
                    add(id, rt);
                }
            } else {
                for (const adacpp::ngeom::NgeomRoot &root : roots) {
                    std::string rt;
                    long solid = em.emit_solid(out, root, rt);
                    if (!solid)
                        continue;
                    add(solid, rt);
                    if (p.has_color)
                        mw_->style(out, solid, p.color);
                    else if (root.has_color)
                        mw_->style(out, solid, {root.cr, root.cg, root.cb, root.ca});
                }
                if (!roots.empty() && items.size() < roots.size())
                    issues_.push_back({label, o.guid,
                                       std::to_string(roots.size() - items.size()) + " of " +
                                           std::to_string(roots.size()) + " body solid(s) not writable as IFC"});
            }
            if (!p.cuts.empty() && !items.empty()) {
                if (!p.mapped.empty() || rep_type == "Curve3D" || rep_type == "Curve2D")
                    throw std::invalid_argument("native IFC writer: '" + label +
                                                "' has cuts, but its body is not a solid to cut");
                // IfcBooleanClippingResult takes a swept solid (or a clipping) as its first operand;
                // anything else is cut by an IfcBooleanResult.
                const bool clipping = rep_type == "SweptSolid" || rep_type == "AdvancedSweptSolid";
                for (long &id : items)
                    id = cut(out, id, p.cuts, clipping);
                rep_type = clipping ? "Clipping" : "CSG";
            }
            std::vector<long> reps;
            if (place.fit == tf::Fit::Degenerate || (place.fit == tf::Fit::Sheared && p.has_axis_node)) {
                if (p.has_axis_node || p.axis.size() >= 2)
                    issues_.push_back({label, o.guid, "its axis is not written: its placement " + unheld(place)});
            } else if (p.has_axis_node) {
                reps.push_back(mw_->axis_rep_node(out, p.axis_node, rest ? &place.rest : nullptr));
            } else if (p.axis.size() >= 2) {
                if (place.fit != tf::Fit::Rigid)
                    for (std::array<double, 3> &pt : p.axis)
                        pt = tf::apply(place.rest, pt);
                reps.push_back(mw_->axis_rep(out, p.axis));
            }
            if (!items.empty()) {
                reps.push_back(mw_->entity(out, "IFCSHAPEREPRESENTATION(#" + std::to_string(ctx_body_) + ",'Body','" +
                                                    rep_type + "'," + me::MemberWriter::refs(items) + ")"));
                if (p.mapped.empty()) {
                    body_rep_[o.guid] = reps.back();
                    if (rest)
                        reps.back() = mw_->mapped_rep(out, ctx_body_, "Body", reps.back(), place.rest);
                }
            }
            long pds = reps.empty()
                           ? 0
                           : mw_->entity(out, "IFCPRODUCTDEFINITIONSHAPE($,$," + me::MemberWriter::refs(reps) + ")");
            me::Member m;
            fill_member(m, p, o, local, rel.lp);
            long lp = mw_->placement(out, local, rel.lp);
            product = mw_->product_entity(out, m, lp, pds);
            mw_->attach(out, product, m);
            placed_[o.guid] = {lp, place.rigid, world};
        }
        guid_ids_[o.guid] = product;
        child_of(parent, product, def.name, label, o.guid);
        for (const Opening &op : p.openings)
            opening(out, em, product, o.guid, label, op);
        ports(out, product, o);
        return product;
    }

    // A record with no product description: an IfcBuildingElementProxy per placement, its body
    // shared (IfcMappedItem) when it has several.
    void anonymous(std::string &out, adacpp::ifc_emit::BrepEmitter &em, const std::string &name,
                   const std::vector<adacpp::ngeom::NgeomRoot> &roots,
                   const std::vector<std::array<float, 16>> &transforms,
                   const std::vector<std::vector<std::pair<int, std::string>>> &paths) {
        if (transforms.size() <= 1) {
            Product p;
            p.obj.ifc_class = "IfcBuildingElementProxy";
            p.obj.guid = next_guid();
            p.obj.name = name;
            product(out, em, p, roots, transforms,
                    paths.empty() ? std::vector<std::pair<int, std::string>>{} : paths[0]);
            return;
        }
        std::vector<long> items;
        std::string rep_type;
        for (const adacpp::ngeom::NgeomRoot &root : roots) {
            std::string rt;
            long solid = em.emit_solid(out, root, rt);
            if (!solid)
                continue;
            items.push_back(solid);
            rep_type = rep_type.empty() || rep_type == rt ? rt : std::string("SolidModel");
            if (root.has_color)
                mw_->style(out, solid, {root.cr, root.cg, root.cb, root.ca});
        }
        if (items.empty()) {
            issues_.push_back({name, "", "body not writable as IFC"});
            return;
        }
        long rep = mw_->entity(out, "IFCSHAPEREPRESENTATION(#" + std::to_string(ctx_body_) + ",'Body','" + rep_type +
                                        "'," + me::MemberWriter::refs(items) + ")");
        mw_->representation_map(out, rep);
        for (size_t k = 0; k < transforms.size(); ++k) {
            Mat4 T{};
            for (int i = 0; i < 16; ++i)
                T[i] = transforms[k][i];
            tf::Operator<double> op;
            if (!tf::operator_of(T, op)) {
                issues_.push_back({name, "",
                                   "its copy " + std::to_string(k + 1) + " of " + std::to_string(transforms.size()) +
                                       " is not written: its placement " + unheld(tf::split(T))});
                continue;
            }
            long mi = mw_->mapped_item(out, rep, op);
            long sr = mw_->entity(out, "IFCSHAPEREPRESENTATION(#" + std::to_string(ctx_body_) +
                                           ",'Body','MappedRepresentation',(#" + std::to_string(mi) + "))");
            long pds = mw_->entity(out, "IFCPRODUCTDEFINITIONSHAPE($,$,(#" + std::to_string(sr) + "))");
            const auto path = k < paths.size() ? paths[k] : std::vector<std::pair<int, std::string>>{};
            std::string parent = path.size() > 1 ? zone_for(path) : default_parent();
            Placed rel = placed_of(parent);
            const std::string leaf = !path.empty() && !path.back().second.empty() ? path.back().second : name;
            const std::string g = next_guid();
            long lp = mw_->placement(out, rel.lp ? inverse(rel.world) : identity(), rel.lp);
            long product =
                mw_->entity(out, "IFCBUILDINGELEMENTPROXY('" + g + "'," + mw_->owner_history() + ",'" + me::text(leaf) +
                                     "',$,$,#" + std::to_string(lp) + ",#" + std::to_string(pds) + ",$,$)");
            guid_ids_[g] = product;
            child_of(parent, product, "IfcBuildingElementProxy", leaf, g);
        }
    }

    // Everything that refers across products: containment, materials, groups, types, relations.
    void finish(std::string &out) {
        // Zones made from record paths.
        for (const auto &[parent, kids] : pending_) {
            auto it = guid_ids_.find(parent);
            long pid = 0;
            std::string pclass;
            if (it != guid_ids_.end()) {
                pid = it->second;
                pclass = class_of_[parent];
            } else {
                for (const Child &c : kids)
                    issues_.push_back({c.label, c.guid,
                                       "parent '" + parent + "' is not in the file; placed in the default container"});
                const std::string d = default_parent();
                pid = guid_ids_.at(d);
                pclass = class_of_[d];
                for (const Child &c : kids)
                    relate(pid, pclass, c);
                continue;
            }
            for (const Child &c : kids)
                relate(pid, pclass, c);
        }
        pending_.clear();
        for (const auto &[pid, kids] : aggregates_)
            mw_->entity(out, "IFCRELAGGREGATES('" + next_guid() + "'," + mw_->owner_history() + ",$,$,#" +
                                 std::to_string(pid) + "," + me::MemberWriter::refs(kids) + ")");
        for (const auto &[pid, kids] : contained_)
            mw_->entity(out, "IFCRELCONTAINEDINSPATIALSTRUCTURE('" + next_guid() + "'," + mw_->owner_history() +
                                 ",$,$," + me::MemberWriter::refs(kids) + ",#" + std::to_string(pid) + ")");
        mw_->finish(out);
        for (const Group &g : model_.groups)
            group(out, g);
        for (const TypeObj &t : model_.types)
            type(out, t);
        for (const Relation &r : model_.relations)
            relation(out, r);
    }

private:
    std::map<std::string, long> body_rep_; //!< product guid -> its Body IfcShapeRepresentation
    std::set<std::string> refused_;        //!< products whose body was not written (an Issue says why)

    // Why a body can't be written under `s`, after "its placement ".
    static std::string unheld(const tf::Split &s) {
        return s.fit == tf::Fit::Sheared ? "is sheared, which no transformation operator can hold"
                                         : "flattens it or is not finite";
    }
    // An object without a body has a frame only. A scale changes nothing of it, and one that is mirrored keeps its
    // origin, z and x; one that is sheared or flattened can't keep its axes.
    void check_frame(const tf::Split &s, const std::string &label, const std::string &guid) {
        if (!s.holds_body())
            issues_.push_back({label, guid,
                               std::string("its placement is ") +
                                   (s.fit == tf::Fit::Sheared ? "sheared" : "flattened or not finite") +
                                   ": written with the nearest right-handed axes"});
    }

    // Schema::render with nested entity values written through the member writer.
    std::string render(std::string &out, const std::string &cls, const sc::AttrMap &a) {
        const sc::NodeWriter nw = mw_->node_writer(out);
        return schema_.render(cls, a, &nw);
    }

    // The representation type of an item of class `cls` (IfcShapeRepresentationTypes).
    std::string rep_type_of(const std::string &cls) const {
        static const std::pair<const char *, const char *> by[] = {
            {"IfcBooleanClippingResult", "Clipping"},
            {"IfcBooleanResult", "CSG"},
            {"IfcCsgPrimitive3D", "CSG"},
            {"IfcCsgSolid", "CSG"},
            {"IfcSweptDiskSolid", "AdvancedSweptSolid"},
            {"IfcSectionedSolid", "AdvancedSweptSolid"},
            {"IfcFixedReferenceSweptAreaSolid", "AdvancedSweptSolid"},
            {"IfcDirectrixCurveSweptAreaSolid", "AdvancedSweptSolid"},
            {"IfcSurfaceCurveSweptAreaSolid", "AdvancedSweptSolid"},
            {"IfcExtrudedAreaSolidTapered", "AdvancedSweptSolid"},
            {"IfcRevolvedAreaSolidTapered", "AdvancedSweptSolid"},
            {"IfcSweptAreaSolid", "SweptSolid"},
            {"IfcAdvancedBrep", "AdvancedBrep"},
            {"IfcFacetedBrep", "Brep"},
            {"IfcTessellatedItem", "Tessellation"},
            {"IfcFaceBasedSurfaceModel", "SurfaceModel"},
            {"IfcShellBasedSurfaceModel", "SurfaceModel"},
            {"IfcAdvancedFace", "AdvancedSurface"},
            {"IfcMappedItem", "MappedRepresentation"},
            {"IfcBoundingBox", "BoundingBox"},
            {"IfcSurface", "Surface3D"},
            {"IfcCurve", "Curve3D"},
            {"IfcGeometricSet", "GeometricSet"},
            {"IfcPoint", "Point"},
        };
        for (const auto &[c, t] : by)
            if (schema_.is_a(cls, c))
                return t;
        return "SolidModel";
    }

    // `item` cut by each half-space in turn.
    long cut(std::string &out, long item, const std::vector<me::Cut> &cuts, bool clipping) {
        for (const me::Cut &c : cuts) {
            long plane = mw_->entity(
                out,
                "IFCPLANE(" + ref(axis_place(out, c.origin, c.normal, c.has_xdir ? c.xdir : perp(c.normal))) + ")");
            long hs = mw_->entity(out, "IFCHALFSPACESOLID(" + ref(plane) + "," + (c.agreement ? ".T." : ".F.") + ")");
            item = mw_->entity(out, std::string(clipping ? "IFCBOOLEANCLIPPINGRESULT" : "IFCBOOLEANRESULT") +
                                        "(.DIFFERENCE.," + ref(item) + "," + ref(hs) + ")");
        }
        return item;
    }
    long axis_place(std::string &out, const std::array<double, 3> &o, const std::array<double, 3> &z,
                    const std::array<double, 3> &x) {
        long p = point3(out, o);
        return mw_->entity(out,
                           "IFCAXIS2PLACEMENT3D(" + ref(p) + "," + ref(dir3(out, z)) + "," + ref(dir3(out, x)) + ")");
    }
    static std::array<double, 3> perp(const std::array<double, 3> &n) {
        std::array<double, 3> a =
            std::abs(n[0]) < 0.9 ? std::array<double, 3>{1, 0, 0} : std::array<double, 3>{0, 1, 0};
        double d = a[0] * n[0] + a[1] * n[1] + a[2] * n[2];
        std::array<double, 3> x{a[0] - d * n[0], a[1] - d * n[1], a[2] - d * n[2]};
        double l = std::sqrt(x[0] * x[0] + x[1] * x[1] + x[2] * x[2]);
        return l > 0 ? std::array<double, 3>{x[0] / l, x[1] / l, x[2] / l} : std::array<double, 3>{1, 0, 0};
    }

    long point3(std::string &out, const std::array<double, 3> &p) {
        return mw_->entity(out, "IFCCARTESIANPOINT(" + me::MemberWriter::p3(p) + ")");
    }
    long dir3(std::string &out, const std::array<double, 3> &v) {
        return mw_->entity(out, "IFCDIRECTION(" + me::MemberWriter::p3(v) + ")");
    }
    std::string ref(long id) const {
        return "#" + std::to_string(id);
    }

    // A mapped copy of a product's Body (the source must already be written: records stream in order), further moved
    // by `rest` if given: what this product's placement can't hold. 0 if it can't be written: an Issue says why.
    long mapped_item(std::string &out, const MappedItem &mi, const Mat4 *rest, const std::string &label,
                     const std::string &guid) {
        auto rep = body_rep_.find(mi.source);
        if (rep == body_rep_.end() && refused_.count(mi.source)) {
            issues_.push_back({label, guid, "its copy of '" + mi.source + "' is not written: neither is that body"});
            return 0;
        }
        if (rep == body_rep_.end())
            throw std::invalid_argument("native IFC writer: '" + label + "' maps the body of '" + mi.source +
                                        "', which is not a product with a body written before it");
        if (tf::split(mi.transform).fit == tf::Fit::Degenerate)
            throw std::invalid_argument("native IFC writer: '" + label + "' has a degenerate mapped-item transform");
        const Mat4 T = rest ? mul(*rest, mi.transform) : mi.transform;
        tf::Operator<double> op;
        if (!tf::operator_of(T, op, /*separate=*/true)) {
            issues_.push_back(
                {label, guid, "its copy of '" + mi.source + "' is not written: its transform " + unheld(tf::split(T))});
            return 0;
        }
        return mw_->mapped_item(out, rep->second, op);
    }

    // A CSG primitive or a tessellated face set (Item).
    long item(std::string &out, const Item &it, const std::string &label, std::string &rep_type) {
        auto dim = [&](const char *k) {
            auto d = it.dims.find(k);
            if (d == it.dims.end() || !(d->second > 0))
                throw std::invalid_argument("native IFC writer: '" + label + "' item '" + it.kind + "' needs " + k +
                                            " > 0");
            return me::real(d->second);
        };
        auto position = [&]() {
            long o = point3(out, it.origin);
            return ref(mw_->entity(out, "IFCAXIS2PLACEMENT3D(" + ref(o) + "," + ref(dir3(out, it.axis)) + "," +
                                            ref(dir3(out, it.ref)) + ")"));
        };
        rep_type = "CSG";
        if (it.kind == "block")
            return mw_->entity(out, "IFCBLOCK(" + position() + "," + dim("x_length") + "," + dim("y_length") + "," +
                                        dim("z_length") + ")");
        if (it.kind == "cylinder")
            return mw_->entity(out, "IFCRIGHTCIRCULARCYLINDER(" + position() + "," + dim("height") + "," +
                                        dim("radius") + ")");
        if (it.kind == "cone")
            return mw_->entity(out, "IFCRIGHTCIRCULARCONE(" + position() + "," + dim("height") + "," +
                                        dim("bottom_radius") + ")");
        if (it.kind == "sphere")
            return mw_->entity(out, "IFCSPHERE(" + position() + "," + dim("radius") + ")");
        if (it.kind == "pyramid")
            return mw_->entity(out, "IFCRECTANGULARPYRAMID(" + position() + "," + dim("x_length") + "," +
                                        dim("y_length") + "," + dim("height") + ")");
        if (it.kind == "entity") {
            long id = mw_->node(out, it.entity);
            rep_type = it.rep_type.empty() ? rep_type_of(it.entity.s) : it.rep_type;
            return id;
        }
        if (it.kind == "curve") {
            me::Curve c = it.curve;
            c.dim = 3;
            long id = mw_->curve_entity(out, c);
            if (!id)
                throw std::invalid_argument("native IFC writer: '" + label + "' curve item needs >= 2 points");
            rep_type = "Curve3D";
            return id;
        }
        if (it.kind != "triangulated" && it.kind != "polygonal")
            throw std::invalid_argument("native IFC writer: '" + label + "' has an item of unknown kind '" + it.kind +
                                        "'");
        rep_type = "Tessellation";
        const long n = (long) it.coordinates.size();
        if (n < 3 || it.faces.empty())
            throw std::invalid_argument("native IFC writer: '" + label + "' " + it.kind +
                                        " item needs coordinates and faces");
        std::string pts = "(";
        for (long i = 0; i < n; ++i)
            pts += (i ? "," : "") + me::MemberWriter::p3(it.coordinates[i]);
        pts += ")";
        long pl = mw_->entity(out, "IFCCARTESIANPOINTLIST3D(" + pts + (ifc4x3_ ? ",$)" : ")"));
        auto loop = [&](const std::vector<int> &ix, size_t min) {
            if (ix.size() < min)
                throw std::invalid_argument("native IFC writer: '" + label + "' has a face with too few corners");
            std::string s = "(";
            for (size_t k = 0; k < ix.size(); ++k) {
                if (ix[k] < 0 || ix[k] >= n)
                    throw std::invalid_argument("native IFC writer: '" + label + "' has a face index out of range");
                s += (k ? "," : "") + std::to_string(ix[k] + 1);
            }
            return s + ")";
        };
        const std::string closed = it.has_closed ? (it.closed ? ".T." : ".F.") : "$";
        if (it.kind == "triangulated") {
            std::string tris = "(";
            for (size_t f = 0; f < it.faces.size(); ++f) {
                if (it.faces[f].size() != 3)
                    throw std::invalid_argument("native IFC writer: '" + label +
                                                "' triangulated face is not a triangle");
                tris += (f ? "," : "") + loop(it.faces[f], 3);
            }
            tris += ")";
            return mw_->entity(out, "IFCTRIANGULATEDFACESET(" + ref(pl) + ",$," + closed + "," + tris + ",$)");
        }
        std::vector<long> faces;
        for (size_t f = 0; f < it.faces.size(); ++f) {
            const bool holes = f < it.inner_faces.size() && !it.inner_faces[f].empty();
            if (!holes) {
                faces.push_back(mw_->entity(out, "IFCINDEXEDPOLYGONALFACE(" + loop(it.faces[f], 3) + ")"));
                continue;
            }
            std::string inner = "(";
            for (size_t h = 0; h < it.inner_faces[f].size(); ++h)
                inner += (h ? "," : "") + loop(it.inner_faces[f][h], 3);
            faces.push_back(
                mw_->entity(out, "IFCINDEXEDPOLYGONALFACEWITHVOIDS(" + loop(it.faces[f], 3) + "," + inner + "))"));
        }
        return mw_->entity(out, "IFCPOLYGONALFACESET(" + ref(pl) + "," + closed + "," + me::MemberWriter::refs(faces) +
                                    ",$)");
    }

    struct Placed {
        long lp = 0;
        Mat4 world = identity(); //!< what the IfcLocalPlacement says: rigid
        Mat4 given = identity(); //!< the matrix it was made from, for what is placed by it without one of its own
    };
    struct Child {
        long id;
        std::string cls, label, guid;
    };

    std::string schema_name_;
    const sc::Schema &schema_;
    double unit_scale_;
    Model model_;
    std::string project_guid_;
    GuidGen gen_;
    bool ifc4x3_ = true;
    me::MemberWriter *mw_ = nullptr;
    long ctx_ = 0, ctx_body_ = 0, ctx_axis_ = 0, oh_ = 0, project_ = 0;
    std::string default_container_;
    std::map<std::string, long> guid_ids_;
    std::map<std::string, std::string> class_of_;
    std::map<std::string, Placed> placed_;
    std::map<std::string, std::vector<Child>> pending_; //!< parent guid -> children (resolved in finish)
    std::map<long, std::vector<long>> aggregates_, contained_;
    std::map<std::vector<int>, std::string> zones_; //!< record-path prefix -> zone guid
    std::vector<Issue> issues_;

    std::string seed_guid() {
        project_guid_ = model_.project.guid.empty() ? GuidGen::random() : model_.project.guid;
        if (!valid_guid(project_guid_))
            throw std::invalid_argument("native IFC writer: project guid '" + project_guid_ +
                                        "' is not a 22-character IFC GUID");
        model_.project.guid = project_guid_;
        if (model_.project.name.empty() && !model_.project.has_name)
            model_.project.name = "adacpp model";
        return project_guid_;
    }

    // The length, area and volume units. The model's quantities are written as given, in its own length
    // unit squared and cubed, so all three follow unit_scale: the same SI prefix, or conversion-based
    // units with the factor, its square and its cube.
    template <class Entity> std::array<long, 3> length_area_volume_units(Entity &&E) const {
        const units::LengthUnit u = units::length_unit(unit_scale_);
        static constexpr const char *TYPE[] = {"LENGTHUNIT", "AREAUNIT", "VOLUMEUNIT"};
        static constexpr const char *SI_NAME[] = {"METRE", "SQUARE_METRE", "CUBIC_METRE"};
        static constexpr const char *MEASURE[] = {"IFCLENGTHMEASURE", "IFCAREAMEASURE", "IFCVOLUMEMEASURE"};
        static constexpr const char *POWER[] = {"", "square ", "cubic "}; // "square inch"
        std::array<long, 3> ids{};
        double factor = 1.0;
        for (int k = 0; k < 3; ++k) {
            const std::string type = std::string(".") + TYPE[k] + ".";
            const long si = E("IFCSIUNIT(*," + type + "," + u.si_prefix + ",." + SI_NAME[k] + ".)");
            ids[k] = si;
            if (!u.conversion)
                continue;
            factor *= u.factor;
            const long dims = E("IFCDIMENSIONALEXPONENTS(" + std::to_string(k + 1) + ",0,0,0,0,0,0)");
            const long measure = E(std::string("IFCMEASUREWITHUNIT(") + MEASURE[k] + "(" +
                                   units::exact_real(factor, k ? 15 : 17) + "),#" + std::to_string(si) + ")");
            ids[k] = E("IFCCONVERSIONBASEDUNIT(#" + std::to_string(dims) + "," + type + ",'" + POWER[k] + u.ifc_name +
                       "',#" + std::to_string(measure) + ")");
        }
        return ids;
    }

    static void check_guid(const std::string &g, const std::string &label) {
        if (g.empty())
            throw std::invalid_argument("native IFC writer: '" + label +
                                        "' has no guid (the caller's own is required)");
        if (!valid_guid(g))
            throw std::invalid_argument("native IFC writer: '" + label + "' has guid '" + g +
                                        "', not a 22-character IFC GUID");
    }

    // The explicit attributes plus the shortcuts the class has.
    std::map<std::string, me::Value> merged(const Obj &o) const {
        std::map<std::string, me::Value> m = o.attributes;
        const sc::EntityDef *e = schema_.find(o.ifc_class);
        for (const auto &[k, v] : o.soft)
            if (e && schema_.has_attr(*e, k) && !m.count(k))
                m[k] = v;
        return m;
    }

    sc::AttrMap attrs_of(const Obj &o) {
        sc::AttrMap a;
        for (const auto &[k, v] : merged(o))
            a[k] = sc::Attr::val(v);
        a["GlobalId"] = sc::Attr::text(o.guid);
        if (oh_)
            a["OwnerHistory"] = sc::Attr::of(oh_);
        if (!o.name.empty() || o.has_name)
            a["Name"] = sc::Attr::text(o.name);
        return a;
    }

    void fill_member(me::Member &m, const Product &p, const Obj &o, const Mat4 &local, long rel_lp) {
        m.ifc_class = o.ifc_class;
        m.guid = o.guid;
        m.name = o.name;
        m.has_description = m.has_object_type = false;
        m.attributes = merged(o);
        for (int k = 0; k < 16; ++k)
            m.placement[k] = local[k];
        m.rel_to = rel_lp;
        m.psets = o.psets;
        m.qsets = o.qsets;
        m.has_material = p.has_material;
        m.material = p.material;
        m.has_color = p.has_color;
        m.color = p.color;
        if (p.axis.size() >= 2 && !m.has_axis) {
            m.has_axis = true;
            m.axis_p1 = p.axis.front();
            m.axis_p2 = p.axis.back();
        }
        if (p.has_axis_node) {
            m.has_axis_node = true;
            m.axis_node = p.axis_node;
        }
    }

    long product_without_body(std::string &out, const Product &p, const Obj &o, const Mat4 &local, const Mat4 &world,
                              const Mat4 &given, long rel_lp) {
        me::Member m;
        fill_member(m, p, o, local, rel_lp);
        long lp = mw_->placement(out, local, rel_lp);
        long product = mw_->product_entity(out, m, lp, 0);
        mw_->attach(out, product, m);
        placed_[o.guid] = {lp, world, given};
        return product;
    }

    std::string default_parent() {
        if (!default_container_.empty())
            return default_container_;
        // No containers given: one IfcSpatialZone 'Model' under the project, as the legacy writer.
        Obj z;
        z.ifc_class = "IfcSpatialZone";
        z.guid = next_guid();
        z.name = "Model";
        z.attributes["PredefinedType"].kind = me::Value::Kind::Text;
        z.attributes["PredefinedType"].s = "NOTDEFINED";
        default_container_ = z.guid; // before container(): it asks for no parent, so no recursion
        container(*out_, z);
        return z.guid;
    }

    std::string *out_ = nullptr; //!< the buffer containers made on demand (default and path zones) go to

    // A record path (rep-id, name) levels -> nested IfcSpatialZones (all but the leaf), legacy-style.
    std::string zone_for(const std::vector<std::pair<int, std::string>> &path) {
        std::string parent = default_parent();
        std::vector<int> prefix;
        for (size_t d = 0; d + 1 < path.size(); ++d) {
            prefix.push_back(path[d].first);
            auto it = zones_.find(prefix);
            if (it != zones_.end()) {
                parent = it->second;
                continue;
            }
            Obj z;
            z.ifc_class = "IfcSpatialZone";
            z.guid = next_guid();
            z.name = path[d].second.empty() ? "zone_" + std::to_string(path[d].first) : path[d].second;
            z.parent = parent;
            z.attributes["PredefinedType"].kind = me::Value::Kind::Text;
            z.attributes["PredefinedType"].s = "NOTDEFINED";
            container(*out_, z);
            zones_[prefix] = z.guid;
            parent = z.guid;
        }
        return parent;
    }

    Placed placed_of(const std::string &guid) {
        auto it = placed_.find(guid);
        return it == placed_.end() ? Placed{} : it->second;
    }

    // The IfcLocalPlacement of `s` relative to `rel`.
    long placement(std::string &out, const tf::Split &s, const Placed &rel) {
        return mw_->placement(out, rel.lp ? mul(inverse(rel.world), s.rigid) : s.rigid, rel.lp);
    }

    // A container (spatial element, or an element other products are parts of).
    long container(std::string &out, const Obj &o) {
        const sc::EntityDef &def = schema_.entity(o.ifc_class);
        const std::string label = o.name.empty() ? o.guid : o.name;
        if (!schema_.is_a(def.name, "IfcProduct"))
            throw std::invalid_argument("native IFC writer: container '" + label + "' (" + def.name +
                                        ") is not a product");
        const bool to_project = o.parent.empty() || o.parent == project_guid_;
        Placed rel = to_project ? Placed{} : placed_of(o.parent);
        const Mat4 world = o.has_placement ? o.placement : rel.given;
        const tf::Split place = tf::split(world);
        if (o.has_placement)
            check_frame(place, label, o.guid);
        long lp = placement(out, place, rel);
        sc::AttrMap a = attrs_of(o);
        if (schema_.has_attr(def, "ObjectPlacement"))
            a["ObjectPlacement"] = sc::Attr::of(lp);
        long id = mw_->entity(out, render(out, def.name, a));
        guid_ids_[o.guid] = id;
        class_of_[o.guid] = def.name;
        placed_[o.guid] = {lp, place.rigid, world};
        mw_->attach_psets(out, id, o.psets);
        mw_->attach_qsets(out, id, o.qsets);
        ports(out, id, o);
        if (to_project)
            aggregates_[project_].push_back(id);
        else
            child_of(o.parent, id, def.name, label, o.guid);
        return id;
    }

    void child_of(const std::string &parent, long id, const std::string &cls, const std::string &label,
                  const std::string &guid) {
        class_of_[guid] = cls;
        pending_[parent].push_back({id, cls, label, guid});
    }

    // How a child hangs off its parent: a spatial element aggregates spatial elements and contains
    // elements; an element aggregates its parts. Openings are related by voiding, ports by nesting.
    void relate(long pid, const std::string &pclass, const Child &c) {
        const bool parent_spatial = schema_.is_a(pclass, "IfcSpatialElement");
        const bool child_spatial = schema_.is_a(c.cls, "IfcSpatialElement");
        if (schema_.is_a(c.cls, "IfcFeatureElementSubtraction"))
            return;
        if (parent_spatial && !child_spatial)
            contained_[pid].push_back(c.id);
        else
            aggregates_[pid].push_back(c.id);
    }

    void opening(std::string &out, adacpp::ifc_emit::BrepEmitter &em, long host, const std::string &host_guid,
                 const std::string &host_label, const Opening &op) {
        Obj o = op.obj;
        if (o.ifc_class.empty())
            o.ifc_class = "IfcOpeningElement";
        if (o.guid.empty())
            o.guid = next_guid();
        check_guid(o.guid, host_label + " opening");
        if (o.name.empty())
            o.name = "opening";
        const Placed hp = placed_of(host_guid);
        const Mat4 world = o.has_placement ? o.placement : hp.given;
        const tf::Split place = tf::split(world);
        if (!place.holds_body()) {
            issues_.push_back({host_label + "/" + o.name, o.guid, "not written: its placement " + unheld(place)});
            return;
        }
        adacpp::ngeom::NgeomDoc doc =
            adacpp::ngeom::decode(reinterpret_cast<const uint8_t *>(op.blob.data()), op.blob.size());
        std::vector<long> items;
        std::string rep_type;
        for (const adacpp::ngeom::NgeomRoot &root : doc.roots) {
            std::string rt;
            long solid = em.emit_solid(out, root, rt);
            if (!solid)
                continue;
            items.push_back(solid);
            rep_type = rep_type.empty() || rep_type == rt ? rt : std::string("SolidModel");
        }
        if (items.empty()) {
            issues_.push_back({host_label + "/" + o.name, o.guid, "opening solid not writable as IFC"});
            return;
        }
        long rep = mw_->entity(out, "IFCSHAPEREPRESENTATION(#" + std::to_string(ctx_body_) + ",'Body','" + rep_type +
                                        "'," + me::MemberWriter::refs(items) + ")");
        if (place.fit == tf::Fit::Scaled)
            rep = mw_->mapped_rep(out, ctx_body_, "Body", rep, place.rest);
        long pds = mw_->entity(out, "IFCPRODUCTDEFINITIONSHAPE($,$,(#" + std::to_string(rep) + "))");
        long lp = placement(out, place, hp);
        sc::AttrMap a = attrs_of(o);
        a["ObjectPlacement"] = sc::Attr::of(lp);
        a["Representation"] = sc::Attr::of(pds);
        if (!a.count("PredefinedType") && schema_.has_attr(schema_.entity(o.ifc_class), "PredefinedType"))
            a["PredefinedType"] = sc::Attr::text("OPENING");
        long id = mw_->entity(out, render(out, o.ifc_class, a));
        guid_ids_[o.guid] = id;
        placed_[o.guid] = {lp, place.rigid, world};
        mw_->attach_psets(out, id, o.psets);
        mw_->entity(out, "IFCRELVOIDSELEMENT('" + next_guid() + "'," + mw_->owner_history() + ",$,$,#" +
                             std::to_string(host) + ",#" + std::to_string(id) + ")");
    }

    void ports(std::string &out, long host, const Obj &o) {
        if (o.ports.empty())
            return;
        Placed hp = placed_of(o.guid);
        std::vector<long> ids;
        for (Obj port : o.ports) {
            if (port.ifc_class.empty())
                port.ifc_class = "IfcDistributionPort";
            check_guid(port.guid, (o.name.empty() ? o.guid : o.name) + " port " + port.name);
            const Mat4 world = port.has_placement ? port.placement : hp.given;
            const tf::Split place = tf::split(world);
            if (port.has_placement)
                check_frame(place, port.name.empty() ? port.guid : port.name, port.guid);
            long lp = placement(out, place, hp);
            sc::AttrMap a = attrs_of(port);
            a["ObjectPlacement"] = sc::Attr::of(lp);
            long id = mw_->entity(out, render(out, port.ifc_class, a));
            guid_ids_[port.guid] = id;
            placed_[port.guid] = {lp, place.rigid, world};
            mw_->attach_psets(out, id, port.psets);
            ids.push_back(id);
        }
        mw_->entity(out, "IFCRELNESTS('" + next_guid() + "'," + mw_->owner_history() + ",$,$,#" + std::to_string(host) +
                             "," + me::MemberWriter::refs(ids) + ")");
    }

    std::vector<long> resolve(const std::vector<std::string> &guids, const std::string &who) {
        std::vector<long> ids;
        std::set<long> seen;
        for (const std::string &g : guids) {
            auto it = guid_ids_.find(g);
            if (it == guid_ids_.end()) {
                issues_.push_back({who, g, "refers to guid '" + g + "', which is not in the file"});
                continue;
            }
            if (seen.insert(it->second).second)
                ids.push_back(it->second);
        }
        return ids;
    }

    void group(std::string &out, const Group &g) {
        Obj o = g.obj;
        if (o.ifc_class.empty())
            o.ifc_class = "IfcGroup";
        const std::string label = o.name.empty() ? o.guid : o.name;
        check_guid(o.guid, label);
        if (!schema_.is_a(o.ifc_class, "IfcGroup"))
            throw std::invalid_argument("native IFC writer: group '" + label + "' (" + o.ifc_class +
                                        ") is not an IfcGroup");
        long id = mw_->entity(out, render(out, o.ifc_class, attrs_of(o)));
        guid_ids_[o.guid] = id;
        mw_->attach_psets(out, id, o.psets);
        std::vector<long> members = resolve(g.members, label);
        if (!members.empty()) {
            sc::AttrMap a;
            a["GlobalId"] = sc::Attr::text(next_guid());
            if (oh_)
                a["OwnerHistory"] = sc::Attr::of(oh_);
            if (g.has_assign_name)
                a["Name"] = sc::Attr::text(g.assign_name);
            a["RelatedObjects"] = sc::Attr::list(members);
            a["RelatingGroup"] = sc::Attr::of(id);
            mw_->entity(out, render(out, "IfcRelAssignsToGroup", a));
        }
        std::vector<long> services = resolve(g.services, label);
        if (!services.empty()) {
            if (!schema_.is_a(o.ifc_class, "IfcSystem"))
                throw std::invalid_argument("native IFC writer: group '" + label +
                                            "' has services but is not an IfcSystem");
            sc::AttrMap a;
            a["GlobalId"] = sc::Attr::text(next_guid());
            if (oh_)
                a["OwnerHistory"] = sc::Attr::of(oh_);
            a["RelatingSystem"] = sc::Attr::of(id);
            a["RelatedBuildings"] = sc::Attr::list(services);
            mw_->entity(out, render(out, "IfcRelServicesBuildings", a));
        }
    }

    void type(std::string &out, const TypeObj &t) {
        Obj o = t.obj;
        const std::string label = o.name.empty() ? o.guid : o.name;
        check_guid(o.guid, label);
        if (!schema_.is_a(o.ifc_class, "IfcTypeObject"))
            throw std::invalid_argument("native IFC writer: type '" + label + "' (" + o.ifc_class +
                                        ") is not an IfcTypeObject");
        std::vector<long> sets;
        for (const auto &[n, props] : o.psets)
            if (long ps = mw_->property_set(out, n, props))
                sets.push_back(ps);
        sc::AttrMap a = attrs_of(o);
        if (!sets.empty())
            a["HasPropertySets"] = sc::Attr::list(sets);
        long id = mw_->entity(out, render(out, o.ifc_class, a));
        guid_ids_[o.guid] = id;
        std::vector<long> objs = resolve(t.objects, label);
        if (!objs.empty()) {
            sc::AttrMap r;
            r["GlobalId"] = sc::Attr::text(next_guid());
            if (oh_)
                r["OwnerHistory"] = sc::Attr::of(oh_);
            r["RelatedObjects"] = sc::Attr::list(objs);
            r["RelatingType"] = sc::Attr::of(id);
            mw_->entity(out, render(out, "IfcRelDefinesByType", r));
        }
    }

    void relation(std::string &out, const Relation &r) {
        const sc::EntityDef &def = schema_.entity(r.ifc_class);
        if (!schema_.is_a(def.name, "IfcRelationship"))
            throw std::invalid_argument("native IFC writer: relation class '" + r.ifc_class +
                                        "' is not an IfcRelationship");
        const std::string guid = r.guid.empty() ? next_guid() : r.guid;
        check_guid(guid, r.ifc_class);
        sc::AttrMap a;
        a["GlobalId"] = sc::Attr::text(guid);
        if (oh_)
            a["OwnerHistory"] = sc::Attr::of(oh_);
        if (r.has_name)
            a["Name"] = sc::Attr::text(r.name);
        if (r.has_description)
            a["Description"] = sc::Attr::text(r.description);
        const std::string label = r.ifc_class + (r.has_name ? " " + r.name : std::string());
        for (const auto &[k, v] : r.attributes) {
            const sc::AttrDef *ad = nullptr;
            for (const sc::AttrDef &x : def.attrs)
                if (x.name == k)
                    ad = &x;
            if (!ad)
                throw std::invalid_argument("native IFC writer: " + def.name + " has no attribute '" + k + "'");
            const bool given =
                v.kind == me::Value::Kind::Entity || v.kind == me::Value::Kind::Typed ||
                (v.kind == me::Value::Kind::List && !v.items.empty() && v.items[0].kind != me::Value::Kind::Text);
            if (given) { // an entity (or a typed value) stated in place, not a guid
                a[k] = sc::Attr::val(v);
            } else if (ad->kind == "X") {
                if (v.kind != me::Value::Kind::Text)
                    throw std::invalid_argument("native IFC writer: " + def.name + "." + k + " takes a guid");
                std::vector<long> ids = resolve({v.s}, label);
                if (ids.empty())
                    return; // reported by resolve: a relationship missing an end is not written
                a[k] = sc::Attr::of(ids[0]);
            } else if (ad->kind == "A") {
                std::vector<std::string> gs;
                if (v.kind == me::Value::Kind::Text)
                    gs.push_back(v.s);
                else
                    for (const me::Value &x : v.items)
                        gs.push_back(x.s);
                std::vector<long> ids = resolve(gs, label);
                if (ids.empty() && !ad->optional)
                    return;
                a[k] = sc::Attr::list(ids);
            } else {
                a[k] = sc::Attr::val(v);
            }
        }
        mw_->entity(out, render(out, def.name, a));
    }
};

} // namespace adacpp::ifc_product_emit
