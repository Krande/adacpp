// The parts of a STEP file and where each is used, as OCCT's document reader (STEPCAFControl_Reader) lists them: the
// same order, names, colours and places, but as the numbers of their records and without a shape. No OCCT in here.
//
// What that reader does with a file follows from many rules, and a list that differs from it in silence is worse than
// none. So this takes only files whose every kind of record is known not to change the list in another way than the
// one written down here (TAKEN below), and says why it doesn't take any other (ShapeList::not_taken).
//
// The rules, all by the order of the records in the file and not by their numbers:
//  * A product that no NEXT_ASSEMBLY_USAGE_OCCURRENCE puts into another one is a root. The parts below it follow in the
//    order of these occurrences.
//  * A part is named by its PRODUCT, never by its occurrence. What is in a part has no name.
//  * The styles of representations come first, then the others; those a representation of styles lists come where it
//    is, if they aren't after it. The last colour for an item counts, a surface's before a curve's. Without one style
//    on anything else those on representations don't count.
//  * What has a colour in a part, and isn't all of the part, follows it as an entry of its own, in the order in which
//    they got their first colour.
//
// The geometry isn't looked at: a solid, shell or face that OCCT can't make a shape of is in this list, while OCCT's
// has no entry for it and a part without its shape. Whoever makes the shapes has to notice.
#pragma once

#include <algorithm>
#include <array>
#include <charconv>
#include <cmath>
#include <cstdint>
#include <map>
#include <optional>
#include <stdexcept>
#include <string>
#include <string_view>
#include <unordered_map>
#include <unordered_set>
#include <utility>
#include <vector>

#include "step_reader.h"

namespace adacpp::step {

struct ShapeList {
    using Rgb = std::array<double, 3>; // linear, as OCCT holds them
    struct Sub {                       // a solid, shell or face with a colour of its own
        long id = 0;
        std::optional<Rgb> colour;
    };
    struct Part {
        std::string name;
        std::optional<Rgb> colour;
        std::vector<long> bodies; // solids and surface models. Several are one compound, none an empty one.
        std::vector<Sub> subs;
        double scale = 1; // from the unit of its numbers to the file's
    };
    struct Use {
        size_t part = 0;
        Mat4 placement = mat4::ident(); // in the file's unit
    };
    std::vector<Part> parts; // in the order of their first use
    std::vector<Use> uses;   // the list: each a part, followed by its subs
    double metres = 1;       // the file's unit
    std::string not_taken;   // why this can't be told as OCCT does; the rest is empty then
};

class ShapeLister {
public:
    // More places than this, of parts and of the products they are in, aren't listed: a few products that each have
    // the next one twice make billions of them.
    static constexpr size_t MOST_PLACES = 1'000'000;

    // `r` needs no metadata, which has every place of every solid; it gets the units of `idx`.
    ShapeLister(const StreamIndex &idx, Resolver &r) : idx_(idx), r_(r) {}

    ShapeList list() {
        ShapeList out;
        try {
            read_records();
            read_units();
            read_products();
            read_occurrences();
            count_places();
            read_uses();
            read_styles();
            out = std::move(list_);
            out.metres = r_.unit_scale_;
        } catch (const NotTaken &n) {
            out.not_taken = n.what();
        }
        r_.clear_geom_cache();
        return out;
    }

private:
    struct NotTaken : std::runtime_error {
        using std::runtime_error::runtime_error;
    };
    [[noreturn]] static void refuse(const std::string &why) {
        throw NotTaken(why);
    }
    [[noreturn]] static void refuse(long id, const std::string &why) {
        refuse("#" + std::to_string(id) + ": " + why);
    }

    enum class Role : char {
        None, // changes nothing in the list
        Product,
        Definition, // of a product by a representation
        Representation,
        Relation, // of two representations at the same place
        Occurrence,
        Placed, // an occurrence's place
        Style,
        Styles, // a representation of them
        Body,
    };
    static const std::unordered_map<std::string_view, Role> &taken() {
        static const std::unordered_map<std::string_view, Role> TAKEN = [] {
            std::unordered_map<std::string_view, Role> t = {
                {"PRODUCT_DEFINITION", Role::Product},
                {"SHAPE_DEFINITION_REPRESENTATION", Role::Definition},
                {"SHAPE_REPRESENTATION", Role::Representation},
                {"ADVANCED_BREP_SHAPE_REPRESENTATION", Role::Representation},
                {"MANIFOLD_SURFACE_SHAPE_REPRESENTATION", Role::Representation},
                {"SHAPE_REPRESENTATION_RELATIONSHIP", Role::Relation},
                {"NEXT_ASSEMBLY_USAGE_OCCURRENCE", Role::Occurrence},
                {"CONTEXT_DEPENDENT_SHAPE_REPRESENTATION", Role::Placed},
                {"STYLED_ITEM", Role::Style},
                {"OVER_RIDING_STYLED_ITEM", Role::Style},
                {"MECHANICAL_DESIGN_GEOMETRIC_PRESENTATION_REPRESENTATION", Role::Styles},
                {"MANIFOLD_SOLID_BREP", Role::Body},
                {"BREP_WITH_VOIDS", Role::Body},
                {"SHELL_BASED_SURFACE_MODEL", Role::Body},
            };
            for (const char *none :
                 {"", // complex records, see read_records
                      // what solids and surface models are made of
                  "ADVANCED_FACE", "AXIS1_PLACEMENT", "AXIS2_PLACEMENT_2D", "AXIS2_PLACEMENT_3D", "BEZIER_CURVE",
                  "BEZIER_SURFACE", "B_SPLINE_CURVE", "B_SPLINE_CURVE_WITH_KNOTS", "B_SPLINE_SURFACE",
                  "B_SPLINE_SURFACE_WITH_KNOTS", "CARTESIAN_POINT", "CIRCLE", "CLOSED_SHELL", "COMPOSITE_CURVE",
                  "COMPOSITE_CURVE_SEGMENT", "CONICAL_SURFACE", "CYLINDRICAL_SURFACE", "DEFINITIONAL_REPRESENTATION",
                  "DEGENERATE_TOROIDAL_SURFACE", "DIRECTION", "EDGE_CURVE", "EDGE_LOOP", "ELLIPSE", "FACE_BOUND",
                  "FACE_OUTER_BOUND", "FACE_SURFACE", "HYPERBOLA", "INTERSECTION_CURVE", "LINE", "OFFSET_CURVE_3D",
                  "OFFSET_SURFACE", "OPEN_SHELL", "ORIENTED_CLOSED_SHELL", "ORIENTED_EDGE", "ORIENTED_FACE", "PARABOLA",
                  "PCURVE", "PLANE", "POLYLINE", "POLY_LOOP", "QUASI_UNIFORM_CURVE", "QUASI_UNIFORM_SURFACE",
                  "RECTANGULAR_TRIMMED_SURFACE", "SEAM_CURVE", "SPHERICAL_SURFACE", "SURFACE_CURVE",
                  "SURFACE_OF_LINEAR_EXTRUSION", "SURFACE_OF_REVOLUTION", "TOROIDAL_SURFACE", "TRIMMED_CURVE",
                  "UNIFORM_CURVE", "UNIFORM_SURFACE", "VECTOR", "VERTEX_LOOP", "VERTEX_POINT",
                  // products
                  "APPLICATION_CONTEXT", "APPLICATION_PROTOCOL_DEFINITION", "DESIGN_CONTEXT",
                  "ITEM_DEFINED_TRANSFORMATION", "MECHANICAL_CONTEXT", "PRODUCT", "PRODUCT_CATEGORY",
                  "PRODUCT_CATEGORY_RELATIONSHIP", "PRODUCT_CONTEXT", "PRODUCT_DEFINITION_CONTEXT",
                  "PRODUCT_DEFINITION_FORMATION", "PRODUCT_DEFINITION_FORMATION_WITH_SPECIFIED_SOURCE",
                  "PRODUCT_DEFINITION_SHAPE", "PRODUCT_RELATED_PRODUCT_CATEGORY",
                  // units
                  "DIMENSIONAL_EXPONENTS", "LENGTH_MEASURE_WITH_UNIT", "PLANE_ANGLE_MEASURE_WITH_UNIT",
                  "UNCERTAINTY_MEASURE_WITH_UNIT",
                  // styles
                  "COLOUR_RGB", "CURVE_STYLE", "DRAUGHTING_PRE_DEFINED_COLOUR", "DRAUGHTING_PRE_DEFINED_CURVE_FONT",
                  "FILL_AREA_STYLE", "FILL_AREA_STYLE_COLOUR", "PRESENTATION_STYLE_ASSIGNMENT", "SURFACE_SIDE_STYLE",
                  "SURFACE_STYLE_FILL_AREA", "SURFACE_STYLE_USAGE",
                  // who made it, and when
                  "APPROVAL", "APPROVAL_DATE_TIME", "APPROVAL_PERSON_ORGANIZATION", "APPROVAL_ROLE", "APPROVAL_STATUS",
                  "CALENDAR_DATE", "CC_DESIGN_APPROVAL", "CC_DESIGN_DATE_AND_TIME_ASSIGNMENT",
                  "CC_DESIGN_PERSON_AND_ORGANIZATION_ASSIGNMENT", "CC_DESIGN_SECURITY_CLASSIFICATION",
                  "COORDINATED_UNIVERSAL_TIME_OFFSET", "DATE_AND_TIME", "DATE_TIME_ROLE", "LOCAL_TIME", "ORGANIZATION",
                  "PERSON", "PERSON_AND_ORGANIZATION", "PERSON_AND_ORGANIZATION_ROLE", "SECURITY_CLASSIFICATION",
                  "SECURITY_CLASSIFICATION_LEVEL"})
                t.emplace(none, Role::None);
            return t;
        }();
        return TAKEN;
    }

    struct Product {
        explicit Product(long id) : id(id) {}
        long id, rep = 0; // rep: of its shape
        std::vector<size_t> children;
        size_t uses = 0; // as a child
        size_t part = NONE;
    };
    struct Representation {
        std::vector<long> items;
        std::vector<long> bodies;
        size_t product = NONE; // which it is the shape of, itself or through a relation
    };
    struct Occurrence {
        long id = 0;
        size_t parent = NONE, child = NONE;
        std::optional<Mat4> placement;
    };
    static constexpr size_t NONE = static_cast<size_t>(-1);

    const StreamIndex &idx_;
    Resolver &r_;
    ShapeList list_;
    std::map<Role, std::vector<long>> of_; // the records of each role, as the file has them
    std::vector<Product> products_;        // likewise
    std::unordered_map<long, size_t> product_at_;
    std::unordered_map<long, Representation> reps_;
    std::vector<Occurrence> occurrences_; // likewise
    std::unordered_map<long, size_t> occurrence_at_;
    std::unordered_set<long> used_placements_; // by the place of an occurrence

    // Of a record with so many arguments; up to `most` where its kinds differ in that.
    const std::vector<Value> &args(long id, size_t count, size_t most = 0) {
        const Instance *in = r_.inst(id);
        if (!in || in->complex || in->args.size() < count || in->args.size() > std::max(count, most))
            refuse(id, "missing or cut short");
        return in->args;
    }
    // Where a representation doesn't say its unit the reader takes that of the file.
    void check_units(long rep) {
        const std::vector<Value> *units = nullptr;
        if (const Instance *in = r_.inst(ref(args(rep, 3)[2])); in && in->complex)
            units = Resolver::sub(in, "GLOBAL_UNIT_ASSIGNED_CONTEXT");
        if (!units || units->empty())
            refuse(rep, "a representation without units");
        size_t lengths = 0, angles = 0;
        for (const long unit : refs(rep, (*units)[0])) {
            const Instance *in = r_.inst(unit);
            if (!in || !in->complex)
                refuse(unit, "a unit that isn't one");
            lengths += Resolver::sub(in, "LENGTH_UNIT") != nullptr;
            angles += Resolver::sub(in, "PLANE_ANGLE_UNIT") != nullptr;
        }
        if (lengths != 1)
            refuse(rep, "a representation without a unit of length");
        if (angles != 1) // which a cone's slope is in
            refuse(rep, "a representation without a unit of angle");
        // OCCT's reader takes its tolerance from it.
        const auto *closeness = Resolver::sub(r_.inst(ref(args(rep, 3)[2])), "GLOBAL_UNCERTAINTY_ASSIGNED_CONTEXT");
        if (!closeness)
            return;
        for (const long id : refs(rep, closeness->empty() ? Value{} : (*closeness)[0])) {
            const Instance *in = r_.inst(id);
            if (!in || (!in->complex && in->type != "UNCERTAINTY_MEASURE_WITH_UNIT") ||
                (in->complex && !Resolver::sub(in, "UNCERTAINTY_MEASURE_WITH_UNIT")))
                refuse(rep, "an uncertainty that isn't one");
        }
    }
    // Called where nothing read is held: keeps what is parsed from growing with the file.
    void spare() {
        if (r_.parse_cache_.size() > 4096)
            clear_working_map(r_.parse_cache_);
    }
    std::string_view type(long id) const {
        return idx_.type_name(id);
    }
    static long ref(const Value &v) {
        return v.is_ref() ? v.i : 0;
    }
    std::vector<long> refs(long id, const Value &v) {
        std::vector<long> out;
        if (v.kind != Kind::List)
            refuse(id, "no list where one belongs");
        for (const Value &x : v.items)
            if (x.is_ref())
                out.push_back(x.i);
            else
                refuse(id, "a list with something else than references");
        return out;
    }

    void read_records() {
        if (!idx_.has_types())
            refuse("the kinds of its records aren't known");
        const auto &roles = taken();
        std::vector<Role> role_of_type;
        role_of_type.reserve(idx_.type_names.size());
        for (const std::string &name : idx_.type_names) {
            const auto it = roles.find(name);
            role_of_type.push_back(it == roles.end() ? Role::None : it->second);
        }
        std::map<Role, std::vector<std::pair<size_t, long>>> at;
        std::vector<char> known(idx_.type_names.size());
        for (size_t t = 0; t < known.size(); ++t)
            known[t] = roles.count(idx_.type_names[t]) > 0;
        for (size_t i = 0; i < idx_.ids.size(); ++i) {
            if (i && idx_.ids[i] == idx_.ids[i - 1])
                refuse(idx_.ids[i], "two records of one number");
            const uint16_t t = idx_.types[i];
            if (!known[t])
                refuse(idx_.ids[i], "a record " + idx_.type_names[t]);
            if (role_of_type[t] != Role::None)
                at[role_of_type[t]].emplace_back(idx_.offs[i], idx_.ids[i]);
        }
        if (!idx_.lists.complexes.empty())
            refuse(idx_.lists.complexes.front(), "a complex record of an unknown kind");
        for (auto &[role, records] : at) {
            std::sort(records.begin(), records.end());
            std::vector<long> &ids = of_[role];
            ids.reserve(records.size());
            for (const auto &[offset, id] : records)
                ids.push_back(id);
        }
    }

    // OCCT knows no other prefix than these, and neither do we.
    void read_units() {
        r_.unit_scale_ = r_.detect_unit_scale(idx_.lists.units, idx_.lists.absr);
        r_.angle_scale_ = r_.detect_angle_scale(idx_.lists.units);
        for (const long id : idx_.lists.units) {
            spare();
            const Instance *in = r_.inst(id);
            const std::vector<Value> *si = !in                 ? nullptr
                                           : in->complex       ? Resolver::sub(in, "SI_UNIT")
                                           : !in->args.empty() ? &in->args
                                                               : nullptr;
            if (!si || si->empty() || (*si)[0].kind != Kind::Enum)
                continue;
            const std::string_view p = (*si)[0].s;
            if (p != "KILO" && p != "DECI" && p != "CENTI" && p != "MILLI" && p != "MICRO")
                refuse(id, "a unit with the prefix " + std::string(p));
        }
    }

    static bool all_hex(std::string_view s) {
        return s.find_first_not_of("0123456789ABCDEF") == s.npos;
    }

    // The length of the control directive at the start of s, 0 for one that readers don't agree on: cut in two by the
    // end of a line, a page other than the first, half of a surrogate pair, a zero.
    static size_t directive(std::string_view s) {
        if (s.starts_with("\\\\"))
            return 2;
        if (s.starts_with("\\PA\\"))
            return 4;
        if (s.starts_with("\\S\\"))
            return s.size() > 3 && s[3] >= ' ' && s[3] < 0x7F && s[3] != '\'' && s[3] != '\\' ? 4 : 0;
        if (s.starts_with("\\X\\"))
            return s.size() > 4 && all_hex(s.substr(3, 2)) && s.substr(3, 2) != "00" ? 5 : 0;
        const size_t width = s.starts_with("\\X2\\") ? 4 : s.starts_with("\\X4\\") ? 8 : 0;
        const size_t end = width ? s.find("\\X0\\") : s.npos;
        if (end == s.npos || end == 4 || (end - 4) % width || !all_hex(s.substr(4, end - 4)))
            return 0;
        bool half = false;
        for (size_t i = 4; i < end; i += width) {
            uint32_t c = 0;
            std::from_chars(s.data() + i, s.data() + i + width, c, 16);
            const bool low = c >= 0xDC00 && c < 0xE000, high = c >= 0xD800 && c < 0xDC00;
            if (!c || c > 0x10FFFF || low != half || (width == 8 && (low || high)))
                return 0;
            half = high;
        }
        return half ? 0 : end + 4;
    }

    // The text of a string without the ends of lines in it: they are the file's and not the text's.
    static std::string text(long id, const Value &v) {
        if (v.kind != Kind::Str)
            return {};
        const std::string_view raw = v.s;
        std::string plain;
        for (size_t i = 0, n = 0; i < raw.size(); i += n) {
            if (raw[i] == '\\')
                n = directive(raw.substr(i));
            else if (spf::detail::utf8_at(raw, i, n) >= 0x80 && n == 1)
                n = 0; // not UTF-8
            if (!n || !raw[i])
                refuse(id, "a name that readers don't agree on");
            if (raw[i] != '\n' && raw[i] != '\r')
                plain.append(raw, i, n);
        }
        return spf::read_text(plain);
    }

    static bool says_anything(std::string_view s) {
        return std::any_of(s.begin(), s.end(), [](unsigned char c) { return c > ' ' && c != 0x7F; });
    }

    void read_products() {
        for (const long id : of_[Role::Product]) {
            product_at_.emplace(id, products_.size());
            products_.emplace_back(id);
        }
        std::unordered_map<long, size_t> in_reps; // body -> how often a representation has it
        for (const long id : of_[Role::Representation]) {
            spare();
            Representation rep;
            rep.items = refs(id, args(id, 3)[1]);
            for (const long item : rep.items) {
                const std::string_view t = type(item);
                if (t == "MANIFOLD_SOLID_BREP" || t == "BREP_WITH_VOIDS" || t == "SHELL_BASED_SURFACE_MODEL") {
                    if (++in_reps[item] > 1)
                        refuse(item, "in more than one place of the representations");
                    rep.bodies.push_back(item);
                } else if (t != "AXIS2_PLACEMENT_3D") {
                    refuse(id, "a representation with an item " + std::string(t));
                }
            }
            reps_.emplace(id, std::move(rep));
        }
        for (const long id : of_[Role::Definition]) {
            spare();
            const std::vector<Value> &a = args(id, 2);
            const long shape = ref(a[0]), rep = ref(a[1]);
            if (type(shape) != "PRODUCT_DEFINITION_SHAPE")
                refuse(id, "a definition of something else than a product's shape");
            const auto product = product_at_.find(ref(args(shape, 3)[2]));
            const auto at = reps_.find(rep);
            if (product == product_at_.end() || at == reps_.end())
                refuse(id, "a shape of something else than a product, or none");
            Product &p = products_[product->second];
            if (p.rep || at->second.product != NONE)
                refuse(id, "a second shape of a product, or a second product of a shape");
            p.rep = rep;
            at->second.product = product->second;
        }
        std::unordered_set<long> related;
        for (const long id : of_[Role::Relation]) {
            spare();
            const std::vector<Value> &a = args(id, 4);
            long own = ref(a[2]), other = ref(a[3]);
            if (!reps_.count(own) || !reps_.count(other))
                refuse(id, "a relation of something else than two representations");
            if (reps_.at(own).product == NONE)
                std::swap(own, other);
            Representation &of_product = reps_.at(own), &beside = reps_.at(other);
            if (of_product.product == NONE || beside.product != NONE || !related.insert(own).second ||
                !related.insert(other).second)
                refuse(id, "a relation that isn't one of a product's shape with one more representation");
            if (!of_product.bodies.empty() || beside.bodies.empty())
                refuse(id, "a relation of two shapes, or of none");
            Product &p = products_[of_product.product];
            beside.product = of_product.product;
            geometry_.emplace(p.rep, other);
        }
        for (const long body : of_[Role::Body])
            if (!in_reps.count(body))
                refuse(body, "in no representation");
        for (const auto &[id, rep] : reps_)
            if (rep.product == NONE && !rep.bodies.empty())
                refuse(id, "the shape of no product");
        for (const Product &p : products_)
            if (!p.rep)
                refuse(p.id, "a product without a shape");
    }
    std::unordered_map<long, long> geometry_; // a product's representation -> the one that has its bodies

    void read_occurrences() {
        for (const long id : of_[Role::Occurrence]) {
            spare();
            const std::vector<Value> &a = args(id, 6);
            const auto parent = product_at_.find(ref(a[3])), child = product_at_.find(ref(a[4]));
            if (parent == product_at_.end() || child == product_at_.end())
                refuse(id, "an occurrence of something else than a product in a product");
            occurrence_at_.emplace(id, occurrences_.size());
            occurrences_.push_back({id, parent->second, child->second, std::nullopt});
        }
        for (const long id : of_[Role::Placed])
            place(id);
        for (size_t i = 0; i < occurrences_.size(); ++i) {
            const Occurrence &o = occurrences_[i];
            if (!o.placement)
                refuse(o.id, "an occurrence without a place");
            products_[o.parent].children.push_back(i);
            ++products_[o.child].uses;
        }
        for (const Product &p : products_)
            if (!p.children.empty() && (geometry_.count(p.rep) || !reps_.at(p.rep).bodies.empty()))
                refuse(p.id, "a product with a shape of its own and others in it");
    }

    // CONTEXT_DEPENDENT_SHAPE_REPRESENTATION(relation, product_definition_shape)
    void place(long id) {
        spare();
        const std::vector<Value> &a = args(id, 2);
        const long relation = ref(a[0]), shape = ref(a[1]);
        if (type(shape) != "PRODUCT_DEFINITION_SHAPE")
            refuse(id, "a place of something else than an occurrence");
        const auto at = occurrence_at_.find(ref(args(shape, 3)[2]));
        if (at == occurrence_at_.end())
            refuse(id, "a place of something else than an occurrence");
        Occurrence &o = occurrences_[at->second];
        if (o.placement)
            refuse(id, "a second place of an occurrence");
        const Instance *in = r_.inst(relation);
        const auto *reps = in && in->complex ? Resolver::sub(in, "REPRESENTATION_RELATIONSHIP") : nullptr;
        const auto *by = reps ? Resolver::sub(in, "REPRESENTATION_RELATIONSHIP_WITH_TRANSFORMATION") : nullptr;
        if (!reps || reps->size() < 4 || !by || by->empty() || type(ref((*by)[0])) != "ITEM_DEFINED_TRANSFORMATION")
            refuse(id, "a place that no transformation gives");
        const long inner = ref((*reps)[2]), outer = ref((*reps)[3]);
        if (inner != products_[o.child].rep || outer != products_[o.parent].rep)
            refuse(id, "a place given for other representations than those of the occurrence");
        check_units(inner);
        check_units(outer);
        const std::vector<Value> &t = args(ref((*by)[0]), 4);
        const long from = ref(t[2]), to = ref(t[3]);
        const auto has = [&](long rep, long item) {
            const std::vector<long> &items = reps_.at(rep).items;
            return std::find(items.begin(), items.end(), item) != items.end();
        };
        if (!has(inner, from) || !has(outer, to))
            refuse(id, "a place by an item that isn't in its representation");
        for (const Value &item : {t[2], t[3]})
            if (!r_.placed_in_space(item))
                refuse(id, "a place without its three coordinates");
        used_placements_.insert(from);
        used_placements_.insert(to);
        o.placement = r_.link_matrix({from, to, inner, outer});
    }

    // How often each product is placed: once if it is a root, else as often as all it is in together. Nothing is walked
    // here path by path, so that the number is known before any memory is taken for it.
    void count_places() {
        std::vector<size_t> places(products_.size(), 0), left(products_.size()), ready;
        for (size_t p = 0; p < products_.size(); ++p) {
            left[p] = products_[p].uses;
            if (!left[p]) {
                places[p] = 1;
                ready.push_back(p);
            }
        }
        size_t all = 0;
        for (size_t i = 0; i < ready.size(); ++i) { // each after all that it is in
            const size_t p = ready[i];
            all += places[p];
            if (all > MOST_PLACES)
                refuse("more than " + std::to_string(MOST_PLACES) + " places of its products");
            for (const size_t c : products_[p].children) {
                const size_t child = occurrences_[c].child;
                places[child] = std::min(places[child] + places[p], MOST_PLACES + 1);
                if (!--left[child])
                    ready.push_back(child);
            }
        }
        for (size_t p = 0; p < products_.size(); ++p)
            if (left[p])
                refuse(products_[p].id, "a product that is in itself");
    }

    void read_uses() {
        for (size_t p = 0; p < products_.size(); ++p) {
            if (products_[p].uses)
                continue;
            // OCCT moves a root's shape to where an item of its representation says that no occurrence uses.
            for (const long rep : {products_[p].rep, geometry_of(products_[p])})
                for (const long item : reps_.at(rep).items)
                    if (type(item) == "AXIS2_PLACEMENT_3D" && !used_placements_.count(item) &&
                        !mat4::is_identity(mat4::from_frame(r_.placement(item))))
                        refuse(rep, "a shape with a placement of its own");
            use(p, mat4::ident(), 0);
        }
    }

    long geometry_of(const Product &p) const {
        const auto it = geometry_.find(p.rep);
        return it == geometry_.end() ? p.rep : it->second;
    }

    void use(size_t at, const Mat4 &placement, int depth) {
        spare();
        Product &p = products_[at];
        if (depth > 200)
            refuse(p.id, "a product too deep in others");
        if (p.children.empty()) {
            if (p.part == NONE) {
                p.part = list_.parts.size();
                list_.parts.push_back(part(p));
            }
            list_.uses.push_back({p.part, placement});
            return;
        }
        for (const size_t c : p.children)
            // NOLINTNEXTLINE(bugprone-unchecked-optional-access): read_occurrences refuses one without a placement
            use(occurrences_[c].child, mat4::mul(placement, *occurrences_[c].placement), depth + 1);
    }

    ShapeList::Part part(const Product &p) {
        ShapeList::Part out;
        const long formation = ref(args(p.id, 4)[2]);
        const long product = formation ? ref(args(formation, 3, 4)[2]) : 0;
        if (type(product) != "PRODUCT")
            refuse(p.id, "a definition of no product");
        const std::vector<Value> &a = args(product, 4);
        if (a.size() != 4)
            refuse(product, "a product with more than belongs to one");
        out.name = text(product, a[1]);
        if (!says_anything(out.name))
            out.name = text(product, a[0]);
        const long rep = geometry_of(p);
        check_units(rep);
        out.bodies = reps_.at(rep).bodies;
        if (!(r_.representation_length_scale(rep) > 0))
            refuse(rep, "a representation without a unit of length");
        out.scale = r_.rep_factor(rep);
        return out;
    }

    // --- colours

    struct Colours {
        std::optional<ShapeList::Rgb> surface, curve;

        void add(const Colours &c) {
            if (c.surface)
                surface = c.surface;
            if (c.curve)
                curve = c.curve;
        }
        const std::optional<ShapeList::Rgb> &shown() const {
            return surface ? surface : curve;
        }
    };
    struct Target {
        size_t part = NONE;
        long sub = 0; // 0: all of the part
    };
    std::unordered_map<long, size_t> part_of_;    // solid, surface model or representation -> part
    std::unordered_map<long, size_t> part_below_; // shell or face -> part, once a style asks for one
    std::vector<Colours> of_part_;
    std::vector<std::vector<Colours>> of_sub_;
    std::unordered_map<long, size_t> sub_at_; // solid, shell or face -> where it is in its part's subs

    static bool on_representation(std::string_view t) {
        return t.size() >= 20 && t.substr(t.size() - 20) == "SHAPE_REPRESENTATION";
    }

    void read_styles() {
        std::vector<std::pair<size_t, long>> order;
        std::unordered_set<long> seen;
        std::vector<long> on_reps, others;
        const auto add = [&](long style) {
            spare();
            if (type(style) != "STYLED_ITEM" && type(style) != "OVER_RIDING_STYLED_ITEM")
                return;
            if (seen.insert(style).second)
                (on_representation(type(ref(args(style, 3, 4)[2]))) ? on_reps : others).push_back(style);
        };
        const std::vector<long> &styles = of_[Role::Style], &lists = of_[Role::Styles];
        if (styles.empty())
            return;
        for (size_t s = 0, l = 0; s < styles.size() || l < lists.size();) {
            if (l == lists.size() || (s < styles.size() && idx_.offset_of(styles[s]) < idx_.offset_of(lists[l])))
                add(styles[s++]);
            else {
                for (const long item : refs(lists[l], args(lists[l], 3)[1]))
                    add(item);
                ++l;
            }
        }
        if (others.empty()) {
            if (!on_reps.empty()) // which OCCT's reader takes in some files and leaves out in others
                refuse(on_reps[0], "colours of representations alone");
            return;
        }
        for (size_t p = 0; p < list_.parts.size(); ++p)
            for (const long body : list_.parts[p].bodies)
                part_of_.emplace(body, p);
        for (const Product &p : products_)
            if (p.part != NONE && !list_.parts[p.part].bodies.empty())
                part_of_.emplace(geometry_of(p), p.part);
        of_part_.resize(list_.parts.size());
        of_sub_.resize(list_.parts.size());

        std::unordered_set<long> overridden, overridden_by_rep;
        for (const long id : styles)
            if (type(id) == "OVER_RIDING_STYLED_ITEM") {
                spare();
                const std::vector<Value> &a = args(id, 4);
                overridden.insert(ref(a[3]));
                if (on_representation(type(ref(a[2]))))
                    overridden_by_rep.insert(ref(a[3]));
            }
        for (const long id : on_reps)
            if (!overridden_by_rep.count(id))
                apply(id, 0);
        for (const long id : others)
            if (!overridden.count(id))
                apply(id, 0);
        for (size_t p = 0; p < list_.parts.size(); ++p) {
            list_.parts[p].colour = of_part_[p].shown();
            for (size_t s = 0; s < of_sub_[p].size(); ++s)
                list_.parts[p].subs[s].colour = of_sub_[p][s].shown();
        }
    }

    void apply(long id, int depth) {
        spare();
        if (type(id) == "OVER_RIDING_STYLED_ITEM") {
            const long under = ref(args(id, 4)[3]);
            if (depth > 100 || (type(under) != "STYLED_ITEM" && type(under) != "OVER_RIDING_STYLED_ITEM"))
                refuse(id, "a style over something else than a style");
            apply(under, depth + 1);
        }
        const Target at = target(id, ref(args(id, 3, 4)[2]));
        if (at.part == NONE)
            return;
        const Colours c = colours(id);
        if (!c.surface && !c.curve)
            return;
        if (!at.sub) {
            of_part_[at.part].add(c);
            return;
        }
        std::vector<ShapeList::Sub> &subs = list_.parts[at.part].subs;
        const auto [it, fresh] = sub_at_.emplace(at.sub, subs.size());
        if (fresh) {
            subs.push_back({at.sub, std::nullopt});
            of_sub_[at.part].emplace_back();
        }
        of_sub_[at.part][it->second].add(c);
    }

    Target target(long style, long item) {
        const std::string_view t = type(item);
        if (const auto it = part_of_.find(item); it != part_of_.end()) {
            if (list_.parts[it->second].bodies.size() == 1 || on_representation(t))
                return {it->second, 0};
            if (t == "SHELL_BASED_SURFACE_MODEL")
                refuse(style, "a colour of one surface model in a part of several bodies");
            return {it->second, item};
        }
        if (on_representation(t))
            return {}; // of an assembly, or beside the one with the bodies: OCCT makes no shape of it
        if (t != "CLOSED_SHELL" && t != "ADVANCED_FACE")
            refuse(style, "a style of " + std::string(t.empty() ? "a complex record" : t));
        if (part_below_.empty())
            for (size_t p = 0; p < list_.parts.size(); ++p)
                for (const long body : list_.parts[p].bodies)
                    below(body, p);
        const auto it = part_below_.find(item);
        if (it == part_below_.end() || it->second == NONE)
            refuse(style, "a style of a " + std::string(t) + " that isn't in one solid alone");
        return {it->second, item};
    }
    // Only for solids without a hollow: a surface model's shells and faces, and turned shells, are other shapes for
    // OCCT than the records they come from.
    void below(long body, size_t part) {
        if (type(body) != "MANIFOLD_SOLID_BREP")
            return;
        spare();
        const auto add = [&](long id) {
            const auto [it, fresh] = part_below_.emplace(id, part);
            if (!fresh)
                it->second = NONE;
        };
        const long shell = ref(args(body, 2, 3)[1]);
        if (type(shell) != "CLOSED_SHELL")
            return;
        add(shell);
        for (const long face : refs(shell, args(shell, 2)[1]))
            for (long f = face, level = 0; level < 8; ++level) { // with the face in an ORIENTED_FACE
                add(f);
                if (type(f) != "ORIENTED_FACE")
                    break;
                f = ref(args(f, 4)[2]);
            }
    }

    Colours colours(long style) {
        Colours out;
        for (const long assignment : refs(style, args(style, 3, 4)[1])) {
            if (type(assignment) != "PRESENTATION_STYLE_ASSIGNMENT")
                refuse(style, "a style that isn't assigned plainly");
            for (const long s : refs(assignment, args(assignment, 1)[0])) {
                if (type(s) == "CURVE_STYLE") {
                    if (const long colour = ref(args(s, 4, 5).back())) // after a width of one value or two
                        out.curve = rgb(colour);
                    else
                        out.curve.reset();
                } else if (type(s) == "SURFACE_STYLE_USAGE") {
                    const std::vector<Value> &usage = args(s, 2);
                    const bool back = usage[0].kind == Kind::Enum && usage[0].s == "NEGATIVE";
                    const long side = ref(usage[1]);
                    for (const long fill : refs(side, args(side, 2)[1])) {
                        if (type(fill) != "SURFACE_STYLE_FILL_AREA")
                            refuse(fill, "a surface's style " + std::string(type(fill)));
                        const long area = ref(args(fill, 1)[0]);
                        for (const long f : refs(area, args(area, 2)[1]))
                            if (type(f) != "FILL_AREA_STYLE_COLOUR")
                                refuse(f, "a fill style " + std::string(type(f)));
                            else if (!out.surface || !back)
                                out.surface = rgb(ref(args(f, 2)[1]));
                    }
                } else {
                    refuse(s, "a style " + std::string(type(s)));
                }
            }
        }
        return out;
    }

    // A file's colours are sRGB. OCCT keeps them in 32 bits.
    static double linear(double v) {
        return static_cast<float>(v <= 0.04045 ? v / 12.92 : std::pow((v + 0.055) / 1.055, 2.4));
    }
    ShapeList::Rgb rgb(long id) {
        if (type(id) == "COLOUR_RGB") {
            const std::vector<Value> &a = args(id, 4);
            double c[3], most = 1; // more than 1: a scale up to 255, or any other
            for (int k = 0; k < 3; ++k) {
                c[k] = a[k + 1].as_double();
                if (!(c[k] >= 0 && std::isfinite(c[k])))
                    refuse(id, "a colour below 0");
                most = std::max(most, c[k]);
            }
            return {linear(c[0] / most), linear(c[1] / most), linear(c[2] / most)};
        }
        if (type(id) == "DRAUGHTING_PRE_DEFINED_COLOUR") {
            const Value &name = args(id, 1)[0];
            static const std::map<std::string_view, ShapeList::Rgb> NAMED = {
                {"red", {1, 0, 0}},  {"green", {0, 1, 0}},   {"blue", {0, 0, 1}},  {"yellow", {1, 1, 0}},
                {"cyan", {0, 1, 1}}, {"magenta", {1, 0, 1}}, {"white", {1, 1, 1}}, {"black", {0, 0, 0}}};
            if (const auto it = NAMED.find(name.kind == Kind::Str ? name.s : ""); it != NAMED.end())
                return it->second;
        }
        refuse(id, "a colour that isn't known");
    }
};

inline ShapeList shape_list(const StreamIndex &idx, Resolver &r) {
    return ShapeLister(idx, r).list();
}

} // namespace adacpp::step
