// What a STEP file has and a STEP -> STEP conversion leaves out, by entity type, whether or not anybody thought of that
// type. Like step_to_step.h, no nanobind, OCC or ifcopenshell.
#pragma once

#include <algorithm>
#include <cctype>
#include <cstdint>
#include <map>
#include <string>
#include <string_view>
#include <unordered_map>
#include <unordered_set>
#include <utility>
#include <vector>

#include "../cadit/step/step_reader.h"

namespace adacpp::brep_convert {

// What a record is made of, read without a tree of its values: a single record can be most of a file.
struct RecordToken {
    std::string_view sub; // the type, or the name of the part of a complex record
    int arg;              // which argument, from 0
    int depth;            // 1: the argument itself; 2: in a list, ...
    char kind;            // ' a text, # a reference, 0 a number, ( a list, . an enumeration, $, *, A a name
    long ref;             // of a reference
};

// Call visit(RecordToken) for each value, until it returns false. True when the end of the record was reached: a text
// that was cut off isn't one, and a reference that is cut off isn't visited.
template <class Visit> bool walk_record(std::string_view text, Visit &&visit) {
    const char *p = text.data(), *const end = p + text.size();
    const auto word = [&] {
        const char *from = p;
        while (p < end && (std::isalnum(static_cast<unsigned char>(*p)) || *p == '_'))
            ++p;
        return std::string_view(from, static_cast<size_t>(p - from));
    };
    while (p < end && *p != '=')
        ++p;
    if (p == end)
        return false;
    step::p21_detail::skip_ws(++p, end);
    const bool complex = p < end && *p == '(';
    p += complex;
    do {
        step::p21_detail::skip_ws(p, end);
        if (complex && p < end && *p == ')')
            return true;
        RecordToken t{word(), 0, 1, 0, 0};
        step::p21_detail::skip_ws(p, end);
        if (p == end || *p != '(')
            return false;
        ++p;
        while (t.depth > 0) {
            step::p21_detail::skip_ws(p, end);
            if (p == end || *p == ';')
                return false;
            t.kind = *p;
            t.ref = 0;
            if (*p == ')') {
                --t.depth;
                ++p;
                continue;
            }
            if (*p == ',') {
                t.arg += t.depth == 1;
                ++p;
                continue;
            }
            if (*p == '\'') {
                do { // '' in a text is a quote: two texts for this
                    for (++p; p < end && *p != '\'';)
                        ++p;
                    p += p < end;
                } while (p < end && *p == '\'');
            } else if (*p == '#') {
                for (++p; p < end && *p >= '0' && *p <= '9'; ++p)
                    t.ref = t.ref * 10 + (*p - '0');
                if (p == end)
                    return false;
            } else if (*p == '.') {
                for (++p; p < end && *p != '.';)
                    ++p;
                p += p < end;
            } else if (*p == '(' || *p == '$' || *p == '*') {
                ++p;
            } else {
                t.kind = std::isalpha(static_cast<unsigned char>(*p)) ? 'A' : '0';
                while (p < end && *p != ',' && *p != '(' && *p != ')' && *p != ';')
                    ++p;
            }
            if (!visit(static_cast<const RecordToken &>(t)))
                return true;
            t.depth += t.kind == '(';
        }
    } while (complex);
    return true;
}

// Finds the shapes of a file that no solid of it is, before the solids are read, by what records look like:
//   - what the representations list. A representation is a name, a list of items and a context, whatever its type;
//   - records in no representation, of a type that isn't one of the parts solids consist of, with a name first and
//     then something that leads to such a part, and that no other such record refers to.
// Whoever reads the solids says which of these candidates they consist of. The rest is left out: as a solid, unless its
// type or its form tells that it is something else, so that no solid is missing without a word.
class StepLeftOut {
public:
    struct Counts {
        std::map<std::string, long> solids, others; // by type
    };

    explicit StepLeftOut(const step::StreamIndex &idx) : idx_(idx) {
        if (!idx.has_types())
            return;
        sort_types();
        read_representations();
        find_loose();
    }

    const std::unordered_set<long> &candidates() const {
        return candidates_;
    }

    // `used`: the candidates that solids consist of. `all`: whether every solid was read; if not, nobody knows what
    // the others consist of, and only what is never written is counted.
    // `placed`: the MAPPED_ITEMs whose solids were read, and are written or counted by their reader.
    Counts count(const std::unordered_set<long> &used, bool all, const std::unordered_set<long> &placed) const {
        Counts out;
        out.others = models_;
        for (size_t t = 0; t < types_.size(); ++t) {
            const std::string &type = idx_.type_names[t];
            if (type == "MAPPED_ITEM")
                each_of([t](size_t k) { return k == t; },
                        [&](long id) {
                            if (!placed.count(id))
                                ++(places_solid(id) ? out.solids : out.others)[type];
                        });
            else if (is_counted(types_[t].role) && types_[t].n)
                out.others[type] = types_[t].n;
        }
        for (const long id : candidates_)
            if (all && !used.count(id))
                ++(is_solid(id) ? out.solids : out.others)[kind_of(id)];
        return out;
    }

private:
    enum class Role : char {
        Other,
        Counted,        // see never_kept
        Label,          // the same, of a record that refers to shapes and doesn't consist of them
        Aspect,         // a SHAPE_ASPECT or a subtype
        Style,          // counted by the writer
        Placement,      // no shape
        Solid,          // read as a solid
        Part,           // what solids consist of
        Representation, // has items
        Shape,          // looks like an item that leads to geometry
    };
    struct Type {
        Role role = Role::Other;
        char leads = '?'; // to geometry: 'y', 'n'
        long n = 0;
        std::vector<long> samples;
    };
    static constexpr size_t SAMPLES = 4, HEAD = 512; // records of a type that are looked at, bytes of each

    const step::StreamIndex &idx_;
    std::vector<Type> types_; // parallel to type_names
    std::unordered_set<long> candidates_;
    std::unordered_set<long> settled_; // items of a property or dimension that is counted itself
    std::map<std::string, long> models_;
    mutable std::string scratch_;
    mutable std::map<long, bool> solid_types_, solid_maps_; // what is_solid and places_solid found

    // What nothing of is written, whatever it belongs to, and is counted wherever it is. Only the records that stand
    // for a thing of their own, not the ones they consist of.
    static bool never_kept(std::string_view type) {
        static const std::unordered_set<std::string_view> TYPES = {
            // geometry that is no solid, but for a MAPPED_ITEM of one
            "MAPPED_ITEM", "FACE_BASED_SURFACE_MODEL", "GEOMETRIC_SET", "GEOMETRIC_CURVE_SET", "TESSELLATED_SHELL",
            "TESSELLATED_GEOMETRIC_SET",
            // presentation
            "CONTEXT_DEPENDENT_OVER_RIDING_STYLED_ITEM", "CAMERA_MODEL_D3", "DRAUGHTING_CALLOUT",
            "ANNOTATION_OCCURRENCE", "ANNOTATION_CURVE_OCCURRENCE", "TESSELLATED_ANNOTATION_OCCURRENCE"};
        return TYPES.count(type) > 0;
    }
    static bool is_label(std::string_view type) {
        static const std::unordered_set<std::string_view> TYPES = {
            "PRESENTATION_LAYER_ASSIGNMENT", "INVISIBILITY",
            // properties, dimensions and administration
            "PROPERTY_DEFINITION", "GENERAL_PROPERTY", "MATERIAL_DESIGNATION", "DIMENSIONAL_SIZE",
            "DIMENSIONAL_LOCATION", "DATUM", "DATUM_FEATURE", "DOCUMENT", "DOCUMENT_FILE", "SECURITY_CLASSIFICATION",
            "APPROVAL", "PERSON_AND_ORGANIZATION"};
        return TYPES.count(type) || ends_with(type, "_TOLERANCE");
    }

    // The common types that solids and what is counted above consist of. This list is for speed: a file is mostly
    // these, and records of any other type that look like a shape are read. One missing here is never a shape missing
    // in the counts. One that is here is counted where a representation lists it.
    static bool is_part(std::string_view type) {
        static const std::unordered_set<std::string_view> TYPES = {
            "CARTESIAN_POINT", "POINT_ON_CURVE", "POINT_ON_SURFACE", "DEGENERATE_PCURVE", "EVALUATED_DEGENERATE_PCURVE",
            "DIRECTION", "VECTOR",
            // curves
            "LINE", "CIRCLE", "ELLIPSE", "HYPERBOLA", "PARABOLA", "POLYLINE", "TRIMMED_CURVE", "COMPOSITE_CURVE",
            "COMPOSITE_CURVE_SEGMENT", "COMPOSITE_CURVE_ON_SURFACE", "B_SPLINE_CURVE", "B_SPLINE_CURVE_WITH_KNOTS",
            "BEZIER_CURVE", "UNIFORM_CURVE", "QUASI_UNIFORM_CURVE", "PIECEWISE_BEZIER_CURVE", "SURFACE_CURVE",
            "INTERSECTION_CURVE", "SEAM_CURVE", "PCURVE", "OFFSET_CURVE_2D", "OFFSET_CURVE_3D",
            // surfaces
            "PLANE", "CYLINDRICAL_SURFACE", "CONICAL_SURFACE", "SPHERICAL_SURFACE", "TOROIDAL_SURFACE",
            "DEGENERATE_TOROIDAL_SURFACE", "SURFACE_OF_LINEAR_EXTRUSION", "SURFACE_OF_REVOLUTION", "B_SPLINE_SURFACE",
            "B_SPLINE_SURFACE_WITH_KNOTS", "BEZIER_SURFACE", "UNIFORM_SURFACE", "QUASI_UNIFORM_SURFACE",
            "PIECEWISE_BEZIER_SURFACE", "RECTANGULAR_TRIMMED_SURFACE", "CURVE_BOUNDED_SURFACE", "BOUNDARY_CURVE",
            "OUTER_BOUNDARY_CURVE", "OFFSET_SURFACE",
            // topology
            "VERTEX_POINT", "VERTEX_LOOP", "EDGE_CURVE", "ORIENTED_EDGE", "EDGE_LOOP", "POLY_LOOP", "FACE_BOUND",
            "FACE_OUTER_BOUND", "FACE_SURFACE", "ADVANCED_FACE", "ORIENTED_FACE", "OPEN_SHELL", "CLOSED_SHELL",
            "ORIENTED_OPEN_SHELL", "ORIENTED_CLOSED_SHELL", "CONNECTED_FACE_SET", "CONNECTED_EDGE_SET",
            // the 2D curves of edges: always the lower part of a PCURVE
            "DEFINITIONAL_REPRESENTATION",
            // meshes
            "COORDINATES_LIST", "TRIANGULATED_FACE", "COMPLEX_TRIANGULATED_FACE", "TRIANGULATED_SURFACE_SET",
            "COMPLEX_TRIANGULATED_SURFACE_SET", "CUBIC_BEZIER_TRIANGULATED_FACE", "TESSELLATED_CURVE_SET",
            "TESSELLATED_POINT_SET", "TESSELLATED_CONNECTING_EDGE", "TESSELLATED_EDGE", "TESSELLATED_VERTEX",
            // the frames of a drawing's windows
            "PLANAR_BOX", "PLANAR_EXTENT"};
        return TYPES.count(type) > 0;
    }
    static Role known_role(std::string_view type) {
        static const std::unordered_set<std::string_view> SOLIDS = {"MANIFOLD_SOLID_BREP",
                                                                    "BREP_WITH_VOIDS",
                                                                    "SHELL_BASED_SURFACE_MODEL",
                                                                    "EXTRUDED_AREA_SOLID",
                                                                    "SWEPT_DISK_SOLID",
                                                                    "REVOLVED_AREA_SOLID",
                                                                    "BOOLEAN_RESULT",
                                                                    "EXTRUDED_FACE_SOLID",
                                                                    "REVOLVED_FACE_SOLID",
                                                                    "SPHERE",
                                                                    "CSG_SOLID"};
        // solids that aren't read, whatever a record of them looks like
        static const std::unordered_set<std::string_view> UNREAD = {
            "FACETED_BREP", "TESSELLATED_SOLID", "SURFACE_CURVE_SWEPT_AREA_SOLID", "FIXED_REFERENCE_SWEPT_AREA_SOLID"};
        if (never_kept(type))
            return Role::Counted;
        if (is_label(type))
            return Role::Label;
        if (UNREAD.count(type))
            return Role::Shape;
        if (type == "STYLED_ITEM" || type == "OVER_RIDING_STYLED_ITEM")
            return Role::Style;
        if (type == "AXIS1_PLACEMENT" || type == "AXIS2_PLACEMENT_2D" || type == "AXIS2_PLACEMENT_3D" ||
            type.substr(0, 33) == "CARTESIAN_TRANSFORMATION_OPERATOR")
            return Role::Placement;
        return SOLIDS.count(type) ? Role::Solid : is_part(type) ? Role::Part : Role::Other;
    }
    static bool ends_with(std::string_view s, std::string_view end) {
        return s.size() >= end.size() && s.substr(s.size() - end.size()) == end;
    }

    static bool is_counted(Role role) {
        return role == Role::Counted || role == Role::Label || role == Role::Aspect;
    }

    // -1: no such record. 0: a complex one.
    long type_of(long id) const {
        const auto at = std::lower_bound(idx_.ids.begin(), idx_.ids.end(), id);
        return at == idx_.ids.end() || *at != id ? -1 : idx_.types[static_cast<size_t>(at - idx_.ids.begin())];
    }
    template <class Visit> bool walk(long id, Visit &&visit) const {
        return walk_record(idx_.statement_bytes(id, scratch_), visit);
    }
    // visit(id) for each record of the types for which wanted(type) holds
    template <class Wanted, class Visit> void each_of(Wanted &&wanted, Visit &&visit) const {
        std::vector<char> wants(types_.size(), 0);
        for (size_t t = 1; t < types_.size(); ++t)
            wants[t] = wanted(t);
        if (std::find(wants.begin(), wants.end(), 1) == wants.end())
            return;
        for (size_t i = 0; i < idx_.ids.size(); ++i)
            if (wants[idx_.types[i]])
                visit(idx_.ids[i]);
    }
    auto has_role(Role a, Role b) const {
        return [this, a, b](size_t t) { return types_[t].role == a || types_[t].role == b; };
    }
    auto has_role(Role a) const {
        return has_role(a, a);
    }

    // -- types ----------------------------------------------------------------------------------------------------
    void sort_types() {
        types_.resize(idx_.type_names.size());
        for (size_t i = 0; i < idx_.ids.size(); ++i) {
            Type &t = types_[idx_.types[i]];
            if (++t.n <= static_cast<long>(SAMPLES))
                t.samples.push_back(idx_.ids[i]);
        }
        for (size_t t = 1; t < types_.size(); ++t) {
            types_[t].role = known_role(idx_.type_names[t]);
            if (types_[t].role != Role::Other)
                continue;
            for (const long id : types_[t].samples)
                if (is_representation(id, idx_.type_names[t]))
                    types_[t].role = Role::Representation;
                else if (is_aspect(id))
                    types_[t].role = Role::Aspect;
        }
        for (size_t t = 1; t < types_.size(); ++t)
            if (types_[t].role == Role::Other && leads_to_geometry(static_cast<long>(t), 0))
                types_[t].role = Role::Shape;
    }

    // (name, items, context)
    bool is_representation(long id, std::string_view type) const {
        long context = 0;
        bool fits = true, items = false;
        const auto look = [&](const RecordToken &t) {
            if (t.arg == 0)
                fits = t.kind == '\'' || t.kind == '$';
            else if (t.arg == 1)
                fits = t.kind == '(' || (t.kind == '#' && t.depth > 1), items = items || t.kind == '#'; // also ((#1))
            else if (t.arg == 2)
                context = t.kind == '#' ? t.ref : 0;
            return fits && t.arg < 2;
        };
        std::string head;
        if (!walk_record(idx_.statement_prefix(id, HEAD, head), look) && fits && items) { // a long list
            context = 0;
            walk(id, look);
        }
        return fits && items && (is_context(context) || ends_with(type, "REPRESENTATION"));
    }
    bool is_context(long id) const {
        const long t = id ? type_of(id) : -1;
        constexpr std::string_view CONTEXT = "REPRESENTATION_CONTEXT";
        if (t != 0)
            return t > 0 && ends_with(idx_.type_names[static_cast<size_t>(t)], CONTEXT);
        bool found = false;
        walk(id, [&](const RecordToken &v) { return !(found = ends_with(v.sub, CONTEXT)); });
        return found;
    }
    // (name, description, shape of a product, whether it is on its boundary)
    bool is_aspect(long id) const {
        std::string head;
        bool fits = false;
        walk_record(idx_.statement_prefix(id, HEAD, head), [&](const RecordToken &t) {
            if (t.arg == 2) {
                const long of = t.kind == '#' ? type_of(t.ref) : -1;
                fits = of > 0 && idx_.type_names[static_cast<size_t>(of)] == "PRODUCT_DEFINITION_SHAPE";
                return fits;
            }
            if (t.arg == 3)
                fits = fits && t.kind == '.';
            return t.arg < 3 && t.depth == 1;
        });
        return fits;
    }
    // (name, ...) with a part of a solid, or points, below. A name and then another text is a description of something.
    bool leads_to_geometry(long type, int level) {
        Type &t = types_[static_cast<size_t>(type)];
        if (t.role == Role::Representation || t.role == Role::Aspect)
            return false;
        if (t.role != Role::Other && t.role != Role::Counted && t.role != Role::Label)
            return true;
        if (t.leads != '?' || level > 4)
            return t.leads == 'y';
        t.leads = 'n';
        for (const long id : t.samples) {
            std::string head;
            bool points = false;
            std::vector<long> refs;
            walk_record(idx_.statement_prefix(id, HEAD, head), [&](const RecordToken &v) {
                if ((v.arg == 0 && v.kind != '\'') || (v.arg == 1 && v.depth == 1 && (v.kind == '\'' || v.kind == '$')))
                    return false;
                if (v.kind == '#')
                    refs.push_back(v.ref);
                points = points || (v.depth == 3 && v.kind == '0');
                return true;
            });
            for (const long ref : refs) {
                const long of = points ? -1 : type_of(ref);
                points = points || (of > 0 && leads_to_geometry(of, level + 1)) || (of == 0 && is_complex_item(ref));
            }
            if (points) {
                t.leads = 'y';
                return true;
            }
        }
        return false;
    }

    // -- complex records ------------------------------------------------------------------------------------------
    // The parts of a complex record that say what it is. A representation's: those that aren't called one.
    std::string complex_kind(long id, bool representation) const {
        std::string out;
        walk_subs(id, [&](std::string_view sub) {
            const bool general = representation
                                     ? ends_with(sub, "REPRESENTATION") || sub.substr(0, 14) == "CHARACTERIZED_"
                                     : sub == "REPRESENTATION_ITEM" || is_item(sub);
            if (!general)
                out += (out.empty() ? "" : "+") + std::string(sub);
        });
        return out.empty() && !representation ? "REPRESENTATION_ITEM" : out;
    }
    static bool is_item(std::string_view sub) {
        return sub == "GEOMETRIC_REPRESENTATION_ITEM" || sub == "TOPOLOGICAL_REPRESENTATION_ITEM";
    }
    bool is_complex_item(long id) const {
        bool found = false;
        walk_subs(id, [&](std::string_view sub) { found = found || is_item(sub); });
        return found;
    }
    // Also the parts without arguments, which walk_record passes over.
    template <class Visit> void walk_subs(long id, Visit &&visit) const {
        const std::string_view text = idx_.statement_bytes(id, scratch_);
        const char *p = text.data(), *const end = p + text.size();
        int depth = 0;
        while (p < end) {
            if (*p == '\'') {
                for (++p; p < end && *p != '\'';)
                    ++p;
                p += p < end;
            } else if (depth == 1 && std::isalpha(static_cast<unsigned char>(*p))) {
                const char *from = p;
                while (p < end && (std::isalnum(static_cast<unsigned char>(*p)) || *p == '_'))
                    ++p;
                visit(std::string_view(from, static_cast<size_t>(p - from)));
            } else {
                depth += *p == '(' ? 1 : *p == ')' ? -1 : 0;
                ++p;
                step::p21_detail::skip_ws(p, end);
            }
        }
    }
    std::string kind_of(long id) const {
        const long t = type_of(id);
        return t > 0 ? idx_.type_names[static_cast<size_t>(t)] : complex_kind(id, false);
    }

    // -- candidates -----------------------------------------------------------------------------------------------
    void read_representations() {
        std::vector<std::pair<long, long>> listed; // representation, item that is no solid
        const auto item = [&](long rep, long id) {
            const long t = type_of(id);
            if (t < 0)
                return;
            const Role role = types_[static_cast<size_t>(t)].role;
            const bool solid = t > 0 && role == Role::Solid &&
                               std::binary_search(idx_.lists.roots.begin(), idx_.lists.roots.end(), id);
            if (t == 0 || !(solid || role == Role::Counted || role == Role::Label || role == Role::Style ||
                            role == Role::Placement || role == Role::Aspect || role == Role::Representation))
                listed.emplace_back(rep, id);
        };
        each_of(has_role(Role::Representation), [&](long rep) {
            walk(rep, [&](const RecordToken &t) {
                if (t.arg == 1 && t.kind == '#')
                    item(rep, t.ref);
                return t.arg < 2;
            });
        });
        for (const long rep : idx_.lists.complexes) {
            bool found = false;
            walk(rep, [&](const RecordToken &t) {
                if (t.sub == "REPRESENTATION" && t.arg == 1 && t.kind == '#') {
                    item(rep, t.ref);
                    found = true;
                }
                return true;
            });
            if (const std::string kind = found ? complex_kind(rep, true) : ""; !kind.empty())
                ++models_[kind];
        }
        // An area, a view, a drawing's model: by the names of the standard, a representation that only holds shapes or
        // properties is called one.
        for (size_t t = 1; t < types_.size(); ++t)
            if (types_[t].role == Role::Representation && !ends_with(idx_.type_names[t], "REPRESENTATION"))
                models_[idx_.type_names[t]] += types_[t].n;
        if (listed.empty())
            return;
        const std::unordered_set<long> settled = counted_otherwise();
        for (const auto &[rep, id] : listed)
            (settled.count(rep) ? settled_ : candidates_).insert(id);
    }
    // The representations of properties and dimensions that are counted themselves.
    std::unordered_set<long> counted_otherwise() const {
        std::unordered_set<long> out;
        const auto links = [&](size_t t) {
            const std::string &type = idx_.type_names[t];
            return type == "PROPERTY_DEFINITION_REPRESENTATION" || ends_with(type, "_PROPERTY_REPRESENTATION") ||
                   type == "DIMENSIONAL_CHARACTERISTIC_REPRESENTATION";
        };
        each_of(links, [&](long link) {
            walk(link, [&](const RecordToken &t) {
                if (t.arg == 0) {
                    const long of = t.kind == '#' ? type_of(t.ref) : -1;
                    return of > 0 && types_[static_cast<size_t>(of)].role == Role::Label;
                }
                if (t.kind == '#')
                    out.insert(t.ref);
                return false;
            });
        });
        return out;
    }

    // -- solids and others ----------------------------------------------------------------------------------------
    // What a type's name says: 1 a solid, -1 something else, 0 nothing.
    static int told_by_name(std::string_view type) {
        static const std::unordered_set<std::string_view> SOLIDS = {"SOLID", "BREP", "VOLUME"},
                                                          OTHERS = {
                                                              // points, curves, surfaces, and what is made of them
                                                              "POINT", "POINTS", "CURVE", "CURVES", "LINE", "POLYLINE",
                                                              "WIRE", "WIREFRAME", "VERTEX", "EDGE", "LOOP", "PATH",
                                                              "SURFACE", "FACE", "SHELL", "PLANE", "AREA", "DOMAIN",
                                                              "SET", "2D", "PCURVE", "CIRCLE", "ELLIPSE",
                                                              // drawings
                                                              "ANNOTATION", "TEXT", "SYMBOL", "DRAUGHTING", "CALLOUT",
                                                              "CAMERA", "VIEW", "LEADER", "DIMENSION", "HATCHING",
                                                              "TILES", "FILL", "STYLED", "STYLE", "COLOUR", "LIGHT",
                                                              "PLANAR", "TERMINATOR", "PROJECTION",
                                                              // numbers
                                                              "PLACEMENT", "AXIS", "DIRECTION", "VECTOR",
                                                              "TRANSFORMATION", "MEASURE", "VALUE", "LITERAL",
                                                              "DESCRIPTIVE", "COORDINATES"};
        constexpr std::string_view ITEM = "_REPRESENTATION_ITEM"; // of a value: _GEOMETRIC_... is not a record's type
        int told = ends_with(type, ITEM) ? -1 : 0;
        for (size_t from = 0; from <= type.size();) {
            const size_t to = std::min(type.find('_', from), type.size());
            const std::string_view word = type.substr(from, to - from);
            if (SOLIDS.count(word))
                return 1;
            told = OTHERS.count(word) ? -1 : told;
            from = to + 1;
        }
        return told;
    }
    bool is_solid(long id) const {
        const long t = type_of(id);
        if (t == 0)
            return is_complex_solid(id);
        const auto [known, fresh] = solid_types_.try_emplace(t, false);
        if (fresh) {
            const Role role = types_[static_cast<size_t>(t)].role;
            const int told = told_by_name(idx_.type_names[static_cast<size_t>(t)]);
            known->second = role == Role::Solid || (role != Role::Part && (told > 0 || (told == 0 && has_extent(id))));
        }
        return known->second;
    }
    bool is_complex_solid(long id) const {
        bool geometric = false;
        int told = 0;
        walk_subs(id, [&](std::string_view sub) {
            geometric = geometric || sub == "GEOMETRIC_REPRESENTATION_ITEM";
            if (sub != "REPRESENTATION_ITEM" && !is_item(sub))
                if (const int own = told_by_name(sub); told <= 0 && own != 0)
                    told = own;
        });
        return told > 0 || (told == 0 && geometric);
    }
    // (name, ...) with a number or a reference, and no presentation style in the place after the name.
    bool has_extent(long id) const {
        bool extent = false, styled = false;
        std::vector<long> second;
        walk(id, [&](const RecordToken &t) {
            extent = extent || (t.arg > 0 && (t.kind == '0' || t.kind == '#'));
            if (t.arg == 1 && t.kind == '#' && second.empty())
                second.push_back(t.ref);
            return t.arg < 2 || !extent;
        });
        for (const long ref : second)
            if (const long of = type_of(ref); of > 0)
                styled = idx_.type_names[static_cast<size_t>(of)].find("STYLE") != std::string::npos;
        return extent && !styled;
    }
    // Whether a MAPPED_ITEM('', #map, #target) puts a solid somewhere: REPRESENTATION_MAP(#origin, #representation).
    bool places_solid(long id, int depth = 0) const {
        long map = 0, rep = 0;
        walk(id, [&](const RecordToken &t) {
            map = t.arg == 1 && t.kind == '#' ? t.ref : map;
            return t.arg < 1;
        });
        if (const auto known = solid_maps_.find(map); known != solid_maps_.end())
            return known->second;
        solid_maps_[map] = false; // also for a map that leads back to itself
        walk(map, [&](const RecordToken &t) {
            rep = t.arg == 1 && t.kind == '#' ? t.ref : rep;
            return t.arg < 1;
        });
        std::vector<long> items;
        walk(rep, [&](const RecordToken &t) {
            if (t.arg == 1 && t.kind == '#')
                items.push_back(t.ref);
            return t.arg < 2;
        });
        const bool found = std::any_of(items.begin(), items.end(), [&](long item) {
            const long t = type_of(item);
            if (t > 0 && idx_.type_names[static_cast<size_t>(t)] == "MAPPED_ITEM")
                return depth < 64 && places_solid(item, depth + 1);
            const Role role = t > 0 ? types_[static_cast<size_t>(t)].role : Role::Other;
            return t == 0 || role == Role::Solid || role == Role::Shape || role == Role::Other
                       ? t >= 0 && is_solid(item)
                       : false;
        });
        solid_maps_[map] = found;
        return found;
    }

    void find_loose() {
        std::unordered_set<long> loose, below;
        for (const long id : idx_.lists.complexes)
            if (is_complex_item(id))
                loose.insert(id);
        each_of(has_role(Role::Shape), [&](long id) { loose.insert(id); });
        if (loose.empty())
            return;
        const auto refs = [&](long id) {
            walk(id, [&](const RecordToken &t) {
                if (t.kind == '#' && t.ref != id && loose.count(t.ref))
                    below.insert(t.ref);
                return true;
            });
        };
        each_of(has_role(Role::Shape, Role::Counted), refs);
        for (const long id : idx_.lists.complexes)
            refs(id);
        for (const long id : loose)
            if (!below.count(id) && !settled_.count(id))
                candidates_.insert(id);
    }
};

} // namespace adacpp::brep_convert
