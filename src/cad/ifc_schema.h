// The IFC schema as an SPF writer needs it: every rooted entity's attributes in order, and a writer
// for one entity instance from a name -> value map.
//
// The native IFC writer takes products, spatial levels, groups, systems, types and relationships of
// ANY class -- an IfcPump, an IfcDistributionSystem, an IfcBuildingStorey, an IfcRelConnectsPorts --
// described by their attribute NAMES. Where each value goes, whether it may be left out, whether a
// subtype re-declares it as derived (`*`) and which enumeration items it takes all come from the
// schema; that table is generated from ifcopenshell at development time
// (tools/gen_ifc_schema_table.py -> ifc_schema_table.h), so neither ifcopenshell nor a schema file
// is needed at runtime or in the browser.
//
// Every mistake a caller can make with a class or an attribute (an unknown or abstract class, an
// attribute the class does not have, a value of the wrong kind, an enumeration item the schema does
// not list, a mandatory attribute left out) throws std::invalid_argument: a description that
// cannot be written is reported, never written as an invalid file or dropped.
//
// Dep-free (stdlib only).
#pragma once

#include <array>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <functional>
#include <map>
#include <memory>
#include <mutex>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

#if __has_include(<charconv>)
#include <charconv>
#endif

#include "ifc_schema_table.h"

namespace adacpp::ifc_member_emit {

// A value as its writer types it (a property, an attribute).
struct Value {
    // Entity: an entity instance to write, `s` its class, `fields` its attributes by name (values
    // may be entities again). Typed: a defined-type value for a select attribute, `s` the type
    // (IfcParameterValue, IfcLabel, ...), items[0] its value.
    enum class Kind { None, Real, Int, Bool, Text, List, Map, Entity, Typed } kind = Kind::None;
    double d = 0.0;
    long long i = 0;
    bool b = false;
    std::string s;
    std::vector<Value> items;
    std::vector<std::pair<std::string, Value>> fields; //!< Kind::Map (nested properties) / Entity
    std::string ifc_type; //!< explicit IFC value type ("IFCPRESSUREMEASURE"); empty = by kind
};
using PropSet = std::vector<std::pair<std::string, Value>>;
using PropSets = std::vector<std::pair<std::string, PropSet>>;

// A real that reads back as the same double: the shortest round-trip form where the standard
// library has it, %.17g otherwise. IFC SPF wants a decimal point and an uppercase exponent.
inline std::string real(double x) {
    char buf[40];
    size_t n = 0;
#if defined(__cpp_lib_to_chars) && __cpp_lib_to_chars >= 201611L
    auto r = std::to_chars(buf, buf + sizeof(buf) - 2, x);
    n = (size_t) (r.ptr - buf);
#else
    n = (size_t) std::snprintf(buf, sizeof(buf) - 2, "%.17g", x);
#endif
    std::string s(buf, n);
    for (char &c : s)
        if (c == 'e')
            c = 'E';
    auto epos = s.find('E');
    std::string mant = epos == std::string::npos ? s : s.substr(0, epos);
    std::string exp = epos == std::string::npos ? std::string() : s.substr(epos);
    if (mant.find('.') == std::string::npos && mant.find("inf") == std::string::npos &&
        mant.find("nan") == std::string::npos)
        mant += ".";
    return mant + exp;
}

// An SPF string literal (without the quotes): '' for ', \\ for \, and \X2\...\X0\ (UTF-16 hex) for
// anything outside printable ASCII -- the encoding ifcopenshell and the native reader decode.
inline std::string text(const std::string &s) {
    std::string o;
    o.reserve(s.size());
    auto hex4 = [](unsigned v) {
        static const char *H = "0123456789ABCDEF";
        std::string h(4, '0');
        for (int k = 3; k >= 0; --k, v >>= 4)
            h[k] = H[v & 15];
        return h;
    };
    for (size_t i = 0; i < s.size();) {
        unsigned char c = (unsigned char) s[i];
        if (c >= 0x20 && c < 0x7F) {
            if (c == '\'')
                o += "''";
            else if (c == '\\')
                o += "\\\\";
            else
                o += (char) c;
            ++i;
            continue;
        }
        // Decode one UTF-8 code point (an invalid byte is taken as Latin-1).
        unsigned cp = c;
        size_t len = 1;
        if ((c & 0xE0) == 0xC0 && i + 1 < s.size()) {
            cp = ((c & 0x1F) << 6) | (s[i + 1] & 0x3F);
            len = 2;
        } else if ((c & 0xF0) == 0xE0 && i + 2 < s.size()) {
            cp = ((c & 0x0F) << 12) | ((s[i + 1] & 0x3F) << 6) | (s[i + 2] & 0x3F);
            len = 3;
        } else if ((c & 0xF8) == 0xF0 && i + 3 < s.size()) {
            cp = ((c & 0x07) << 18) | ((s[i + 1] & 0x3F) << 12) | ((s[i + 2] & 0x3F) << 6) | (s[i + 3] & 0x3F);
            len = 4;
        }
        i += len;
        o += "\\X2\\";
        if (cp >= 0x10000) {
            cp -= 0x10000;
            o += hex4(0xD800 + (cp >> 10)) + hex4(0xDC00 + (cp & 0x3FF));
        } else {
            o += hex4(cp);
        }
        o += "\\X0\\";
    }
    return o;
}

inline std::string upper(std::string s) {
    for (char &c : s)
        if (c >= 'a' && c <= 'z')
            c = (char) (c - 32);
    return s;
}

} // namespace adacpp::ifc_member_emit

namespace adacpp::ifc_schema {

using adacpp::ifc_member_emit::Value;

struct AttrDef {
    std::string name;
    std::string kind;     //!< S R I B L E<Enum> X A [<kind> ? (see the generator)
    std::string ref_type; //!< the entity or select a reference (also inside lists) accepts
    bool optional = true;
    bool derived = false;
};

// Writes one Kind::Entity value (and what it refers to) and returns its id.
using NodeWriter = std::function<long(const Value &)>;

struct EntityDef {
    std::string name, super;
    bool abstract = false;
    std::vector<AttrDef> attrs; //!< all attributes, supertypes' first
};

// One attribute value for Schema::render.
struct Attr {
    enum class K { Val, Ref, Refs, Raw } k = K::Val;
    Value v;
    long ref = 0;
    std::vector<long> refs;
    std::string raw;
    static Attr val(Value x) {
        Attr a;
        a.v = std::move(x);
        return a;
    }
    static Attr text(const std::string &s) {
        Attr a;
        a.v.kind = Value::Kind::Text;
        a.v.s = s;
        return a;
    }
    static Attr real(double d) {
        Attr a;
        a.v.kind = Value::Kind::Real;
        a.v.d = d;
        return a;
    }
    static Attr of(long id) {
        Attr a;
        a.k = K::Ref;
        a.ref = id;
        return a;
    }
    static Attr list(std::vector<long> ids) {
        Attr a;
        a.k = K::Refs;
        a.refs = std::move(ids);
        return a;
    }
    static Attr literal(std::string s) {
        Attr a;
        a.k = K::Raw;
        a.raw = std::move(s);
        return a;
    }
};
using AttrMap = std::map<std::string, Attr>;

class Schema {
public:
    // The table for an SPF FILE_SCHEMA name: "IFC4", or any "IFC4X3..." (the ADD2 layout).
    static const Schema &get(const std::string &schema_name) {
        static std::mutex mu;
        static std::map<std::string, std::unique_ptr<Schema>> cache;
        const std::string key = ifc_member_emit::upper(schema_name).rfind("IFC4X3", 0) == 0 ? "IFC4X3" : "IFC4";
        if (ifc_member_emit::upper(schema_name) != "IFC4" && key == "IFC4")
            throw std::invalid_argument("native IFC writer: unsupported schema '" + schema_name +
                                        "' (IFC4 or IFC4X3_ADD2)");
        std::lock_guard<std::mutex> lock(mu);
        auto &slot = cache[key];
        if (!slot)
            slot.reset(new Schema(key == "IFC4" ? ifc_schema_table::kIfc4Lines : ifc_schema_table::kIfc4X3Add2Lines));
        return *slot;
    }

    // The entity by name, case-insensitively; nullptr if the schema has no such entity.
    const EntityDef *find(const std::string &name) const {
        auto it = by_upper_.find(ifc_member_emit::upper(name));
        return it == by_upper_.end() ? nullptr : &it->second;
    }
    // A select's members (entities, selects, defined types); nullptr if `name` is no select.
    const std::vector<std::string> *select_members(const std::string &name) const {
        auto it = selects_.find(ifc_member_emit::upper(name));
        return it == selects_.end() ? nullptr : &it->second;
    }
    // A defined type's value kind and reference type; nullptr if `name` is no defined type.
    const std::pair<std::string, std::string> *defined_type(const std::string &name) const {
        auto it = types_.find(ifc_member_emit::upper(name));
        return it == types_.end() ? nullptr : &it->second;
    }
    // The canonical spelling of a defined type's name ("IFCPARAMETERVALUE" -> "IfcParameterValue").
    std::string type_name(const std::string &name) const {
        auto it = type_names_.find(ifc_member_emit::upper(name));
        return it == type_names_.end() ? name : it->second;
    }
    const std::map<std::string, std::vector<std::string>> &enums() const {
        return enums_;
    }
    // Whether a reference typed `ref` (an entity or a select) accepts an instance of `cls`.
    bool accepts(const std::string &ref, const std::string &cls) const {
        if (ref.empty())
            return true;
        if (find(ref))
            return is_a(cls, ref);
        if (const auto *m = select_members(ref))
            for (const std::string &x : *m)
                if (accepts(x, cls))
                    return true;
        return false;
    }
    // Whether a reference typed `ref` (a select) accepts a value of the defined type `type`.
    bool accepts_type(const std::string &ref, const std::string &type) const {
        if (ifc_member_emit::upper(ref) == ifc_member_emit::upper(type))
            return defined_type(type) != nullptr;
        if (const auto *m = select_members(ref))
            for (const std::string &x : *m)
                if (accepts_type(x, type))
                    return true;
        return false;
    }
    // A writable entity: throws if the class is unknown or abstract.
    const EntityDef &entity(const std::string &name) const {
        const EntityDef *e = find(name);
        if (!e)
            throw std::invalid_argument("native IFC writer: '" + name + "' is not an entity of the schema");
        if (e->abstract)
            throw std::invalid_argument("native IFC writer: '" + e->name + "' is abstract");
        return *e;
    }
    bool is_a(const std::string &cls, const std::string &super) const {
        const std::string want = ifc_member_emit::upper(super);
        for (const EntityDef *e = find(cls); e; e = e->super.empty() ? nullptr : find(e->super))
            if (ifc_member_emit::upper(e->name) == want)
                return true;
        return false;
    }
    const std::vector<std::string> *enum_items(const std::string &name) const {
        auto it = enums_.find(name);
        return it == enums_.end() ? nullptr : &it->second;
    }
    bool has_attr(const EntityDef &e, const std::string &attr) const {
        for (const AttrDef &a : e.attrs)
            if (a.name == attr && !a.derived)
                return true;
        return false;
    }

    // The SPF instance (without '#id=' and ';') of `cls` with the named attribute values. Values that
    // are entities (Kind::Entity, also inside lists) are written through `nw` first; without one
    // they are an error.
    std::string render(const std::string &cls, const AttrMap &attrs, const NodeWriter *nw = nullptr) const {
        const EntityDef &e = entity(cls);
        size_t used = 0;
        std::string out = ifc_member_emit::upper(e.name) + "(";
        for (size_t i = 0; i < e.attrs.size(); ++i) {
            const AttrDef &a = e.attrs[i];
            if (i)
                out += ",";
            auto it = attrs.find(a.name);
            if (a.derived) {
                out += "*";
                if (it != attrs.end())
                    ++used; // a derived attribute's value is the schema's: the caller's is ignored
                continue;
            }
            if (it == attrs.end() || is_null(it->second)) {
                if (!a.optional)
                    throw std::invalid_argument("native IFC writer: " + e.name + "." + a.name + " is mandatory");
                out += "$";
                if (it != attrs.end())
                    ++used;
                continue;
            }
            ++used;
            out += encode(e, a, it->second, nw);
        }
        out += ")";
        if (used != attrs.size())
            for (const auto &[k, v] : attrs) {
                bool known = false;
                for (const AttrDef &a : e.attrs)
                    known = known || a.name == k;
                if (!known)
                    throw std::invalid_argument("native IFC writer: " + e.name + " has no attribute '" + k + "'");
            }
        return out;
    }

private:
    std::map<std::string, EntityDef> by_upper_;
    std::map<std::string, std::vector<std::string>> enums_;
    std::map<std::string, std::vector<std::string>> selects_;          //!< UPPER name -> members
    std::map<std::string, std::pair<std::string, std::string>> types_; //!< UPPER name -> (kind, ref)
    std::map<std::string, std::string> type_names_;                    //!< UPPER name -> name

    static std::vector<std::string> split(const std::string &s, char sep) {
        std::vector<std::string> out;
        size_t a = 0;
        for (;;) {
            size_t b = s.find(sep, a);
            out.push_back(s.substr(a, b == std::string::npos ? std::string::npos : b - a));
            if (b == std::string::npos)
                break;
            a = b + 1;
        }
        return out;
    }

    explicit Schema(const char *const *lines) {
        struct Raw {
            std::string name, super;
            bool abstract;
            std::vector<AttrDef> own;
            std::vector<std::string> derived;
        };
        std::map<std::string, Raw> raw;
        for (const char *const *l = lines; *l; ++l) {
            std::vector<std::string> f = split(*l, '|');
            if (f[0] == "E" && f.size() >= 3) {
                enums_[f[1]] = f[2].empty() ? std::vector<std::string>{} : split(f[2], ',');
                continue;
            }
            if (f[0] == "S" && f.size() >= 3) {
                selects_[ifc_member_emit::upper(f[1])] = f[2].empty() ? std::vector<std::string>{} : split(f[2], ',');
                continue;
            }
            if (f[0] == "T" && f.size() >= 3) {
                std::vector<std::string> k = split(f[2], ':');
                types_[ifc_member_emit::upper(f[1])] = {k[0], k.size() > 1 ? k[1] : std::string()};
                type_names_[ifc_member_emit::upper(f[1])] = f[1];
                continue;
            }
            if (f[0] != "N" || f.size() < 6)
                continue;
            Raw r;
            r.name = f[1];
            r.super = f[2] == "-" ? std::string() : f[2];
            r.abstract = f[3] == "1";
            if (!f[4].empty())
                for (const std::string &ad : split(f[4], ';')) {
                    std::vector<std::string> p = split(ad, ':');
                    AttrDef a;
                    a.name = p[0];
                    a.kind = p.size() > 1 ? p[1] : "?";
                    a.optional = p.size() > 2 && p[2] == "1";
                    a.ref_type = p.size() > 3 ? p[3] : std::string();
                    r.own.push_back(a);
                }
            if (!f[5].empty())
                r.derived = split(f[5], ',');
            raw[r.name] = std::move(r);
        }
        for (const auto &[name, r] : raw) {
            EntityDef e;
            e.name = r.name;
            e.super = r.super;
            e.abstract = r.abstract;
            std::vector<const Raw *> chain;
            for (const Raw *p = &r; p;) {
                chain.push_back(p);
                auto it = p->super.empty() ? raw.end() : raw.find(p->super);
                p = it == raw.end() ? nullptr : &it->second;
            }
            for (auto it = chain.rbegin(); it != chain.rend(); ++it)
                for (const AttrDef &a : (*it)->own)
                    e.attrs.push_back(a);
            for (AttrDef &a : e.attrs)
                for (const std::string &d : r.derived)
                    if (a.name == d)
                        a.derived = true;
            by_upper_[ifc_member_emit::upper(name)] = std::move(e);
        }
    }

    static bool is_null(const Attr &a) {
        return a.k == Attr::K::Val && a.v.kind == Value::Kind::None;
    }

    std::string bad(const EntityDef &e, const AttrDef &a, const std::string &why) const {
        throw std::invalid_argument("native IFC writer: " + e.name + "." + a.name + ": " + why);
    }

    static bool integral(double d) {
        return std::isfinite(d) && std::floor(d) == d && std::fabs(d) < 9.0e15;
    }

    std::string scalar(const EntityDef &e, const AttrDef &a, const std::string &kind, const Value &v) const {
        using K = Value::Kind;
        if (kind == "S") {
            if (v.kind == K::Text)
                return "'" + ifc_member_emit::text(v.s) + "'";
            if (v.kind == K::Real)
                return "'" + ifc_member_emit::text(ifc_member_emit::real(v.d)) + "'";
            if (v.kind == K::Int)
                return "'" + std::to_string(v.i) + "'";
            if (v.kind == K::Bool)
                return v.b ? "'True'" : "'False'";
            return bad(e, a, "expects a string");
        }
        if (kind == "R") {
            if (v.kind == K::Real)
                return ifc_member_emit::real(v.d);
            if (v.kind == K::Int)
                return ifc_member_emit::real((double) v.i);
            return bad(e, a, "expects a number");
        }
        if (kind == "I") {
            if (v.kind == K::Int)
                return std::to_string(v.i);
            if (v.kind == K::Real && integral(v.d))
                return std::to_string((long long) v.d);
            return bad(e, a, "expects an integer");
        }
        if (kind == "B" || kind == "L") {
            if (v.kind == K::Bool)
                return v.b ? ".T." : ".F.";
            if (kind == "L" && v.kind == K::Text && ifc_member_emit::upper(v.s) == "UNKNOWN")
                return ".U.";
            return bad(e, a, kind == "B" ? "expects a bool" : "expects a bool (or 'UNKNOWN')");
        }
        if (kind.size() > 1 && kind[0] == 'E') {
            if (v.kind != K::Text)
                return bad(e, a, "expects an item of " + kind.substr(1));
            std::string item = ifc_member_emit::upper(v.s);
            if (item.size() > 2 && item.front() == '.' && item.back() == '.')
                item = item.substr(1, item.size() - 2);
            const std::vector<std::string> *items = enum_items(kind.substr(1));
            bool ok = false;
            if (items)
                for (const std::string &x : *items)
                    ok = ok || x == item;
            if (!ok)
                return bad(e, a, "'" + v.s + "' is not an item of " + kind.substr(1));
            return "." + item + ".";
        }
        return bad(e, a, "cannot be given as a plain value");
    }

    // A value of `kind` (accepting `ref` where it is a reference), nested entities written through `nw`.
    std::string value(const EntityDef &e, const AttrDef &a, const std::string &kind, const std::string &ref,
                      const Value &v, const NodeWriter *nw) const {
        using K = Value::Kind;
        if (kind == "X") {
            if (v.kind == K::Entity) {
                if (!nw)
                    return bad(e, a, "an entity value cannot be written here");
                if (!accepts(ref, v.s))
                    return bad(e, a, "takes " + ref + ", not " + v.s);
                return "#" + std::to_string((*nw)(v));
            }
            if (v.kind == K::Typed) {
                if (!accepts_type(ref, v.s) || v.items.empty())
                    return bad(e, a, "takes " + ref + ", not a value of type " + v.s);
                const auto *t = defined_type(v.s);
                return ifc_member_emit::upper(type_name(v.s)) + "(" + value(e, a, t->first, t->second, v.items[0], nw) +
                       ")";
            }
            return bad(e, a,
                       "takes " + (ref.empty() ? std::string("a reference") : ref) +
                           " (an entity, or a {type, value} for a select)");
        }
        if (kind == "A" || (kind.size() > 1 && kind[0] == '[')) {
            if (v.kind != K::List)
                return bad(e, a, "expects a list");
            const std::string inner = kind == "A" ? std::string("X") : kind.substr(1);
            std::string s = "(";
            for (size_t i = 0; i < v.items.size(); ++i)
                s += (i ? "," : "") + value(e, a, inner, ref, v.items[i], nw);
            return s + ")";
        }
        if (kind == "?")
            return bad(e, a, "cannot be given (binary values are not supported)");
        if (v.kind == K::Typed) // a defined type stated for a plain attribute: its value is the value
            return v.items.empty() ? bad(e, a, "empty typed value") : value(e, a, kind, ref, v.items[0], nw);
        return scalar(e, a, kind, v);
    }

    std::string encode(const EntityDef &e, const AttrDef &a, const Attr &x, const NodeWriter *nw) const {
        if (x.k == Attr::K::Raw)
            return x.raw;
        if (x.k == Attr::K::Ref) {
            if (a.kind != "X" && a.kind != "?")
                return bad(e, a, "is not a reference");
            return "#" + std::to_string(x.ref);
        }
        if (x.k == Attr::K::Refs) {
            if (a.kind != "A" && a.kind != "?")
                return bad(e, a, "is not a list of references");
            if (x.refs.empty()) {
                if (a.optional)
                    return "$";
                return bad(e, a, "needs at least one reference");
            }
            std::string s = "(";
            for (size_t i = 0; i < x.refs.size(); ++i)
                s += (i ? ",#" : "#") + std::to_string(x.refs[i]);
            return s + ")";
        }
        if ((a.kind == "A" || a.kind[0] == '[') && x.v.kind == Value::Kind::List && x.v.items.empty())
            return a.optional ? std::string("$") : bad(e, a, "needs at least one item");
        return value(e, a, a.kind, a.ref_type, x.v, nw);
    }
};

} // namespace adacpp::ifc_schema
