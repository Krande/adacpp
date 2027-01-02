#pragma once
// Whether a STEP file places its parts so often, or so deep in each other, that a CAD kernel's reader can't be given
// it. Such a reader works out each place of each part, and calls itself for each level: thirty assemblies that each
// have the next one twice take it days, and some thousand levels of one part are more than the stack holds. This looks
// at the file's text before, and only at the few kinds of record that place something.

#include <algorithm>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <string>
#include <string_view>
#include <unordered_map>
#include <unordered_set>
#include <utility>
#include <vector>

#include "../../geom/neutral/amount_limits.h"
#include "step_part21.h"

namespace adacpp::step {

namespace places_detail {

inline char upper(char c) {
    return c >= 'a' && c <= 'z' ? char(c - 'a' + 'A') : c;
}
inline bool same_name(std::string_view a, std::string_view upper_case) {
    return a.size() == upper_case.size() &&
           std::equal(a.begin(), a.end(), upper_case.begin(), [](char x, char y) { return upper(x) == y; });
}
inline std::string_view word_at(const char *p, const char *end) {
    const char *const from = p;
    while (p < end && ((upper(*p) >= 'A' && upper(*p) <= 'Z') || (*p >= '0' && *p <= '9') || *p == '_'))
        ++p;
    return {from, size_t(p - from)};
}
inline const char *find(const char *p, const char *end, char c) {
    const void *const at = p < end ? std::memchr(p, c, size_t(end - p)) : nullptr;
    return at ? static_cast<const char *>(at) : end;
}

// The `;` that ends the statement at `p`: the first one outside of quoted text and comments. `end` if there is none.
inline const char *statement_end(const char *p, const char *end) {
    // Eight characters at a time: whether one of them may be a `;`, a quote or the start of a comment.
    const auto any = [](uint64_t w, char c) {
        w ^= 0x0101010101010101u * uint64_t(static_cast<unsigned char>(c));
        return (w - 0x0101010101010101u) & ~w & 0x8080808080808080u;
    };
    while (p < end) {
        if (end - p >= 8) {
            uint64_t w;
            std::memcpy(&w, p, 8);
            if (!(any(w, ';') | any(w, '\'') | any(w, '/'))) {
                p += 8;
                continue;
            }
        }
        for (; p < end && *p != ';' && *p != '\'' && *p != '/';)
            ++p;
        if (p == end || *p == ';')
            break;
        if (*p == '\'') { // one that stands for itself is there twice, which ends the text and begins it again
            ++p;
            p = p < end && *p == '\'' ? p : find(p, end, '\'');
            p += p < end;
        } else if (p + 1 < end && p[1] == '*') {
            p21_detail::skip_ws(p, end); // and what is behind it
        } else {
            ++p;
        }
    }
    return p;
}

// Calls use(statement) for each from `p` on, without its `;`, until it returns false. Returns where the next starts.
template <class F> const char *each_statement(const char *p, const char *end, F use) {
    for (;;) {
        p21_detail::skip_ws(p, end);
        if (p == end)
            return end;
        const char *const stop = statement_end(p, end);
        const bool more = use(std::string_view(p, size_t(stop - p)));
        p = stop == end ? end : stop + 1;
        if (!more)
            return p;
    }
}

// The statements after DATA; all of them if there is none, and from the next word DATA if the quotes before it don't
// match.
inline std::string_view data_of(std::string_view text) {
    const char *const begin = text.data(), *const end = begin + text.size();
    const auto starts_data = [&](const char *p) {
        const std::string_view word = word_at(p, end);
        p += word.size();
        p21_detail::skip_ws(p, end);
        return same_name(word, "DATA") && p < end && (*p == ';' || *p == '(');
    };
    bool found = false;
    const char *from = each_statement(begin, end, [&](std::string_view s) { return !(found = starts_data(s.data())); });
    if (!found) {
        from = begin;
        for (const char *p = begin; p < end && !found; ++p) { // at the start of a line
            p21_detail::skip_ws(p, end);
            found = starts_data(p); // not at the end, where there is no word
            if (found)
                from = find(p, end, ';');
            p = find(p, end, '\n');
        }
    }
    return {from, size_t(end - from)};
}

// The kinds of record that place something, or say what is placed.
enum class Kinds {
    None,
    Assembly,   // one product in another
    Item,       // a use of a map
    Map,        // of a shape
    Definition, // that a product has a shape
    Shape,      // which one
    Placed,     // which relation places an assembly's part
    Relation,   // between two shapes
    Items,      // a shape
};
inline Kinds kind_of(std::string_view name) {
    const auto ends_with = [&](std::string_view end) {
        return name.size() >= end.size() && same_name(name.substr(name.size() - end.size()), end);
    };
    switch (name.size() < 11 ? ' ' : upper(name.back())) { // next to none gets further than this
    case 'E':
        return same_name(name, "NEXT_ASSEMBLY_USAGE_OCCURRENCE") ? Kinds::Assembly
               : same_name(name, "PRODUCT_DEFINITION_SHAPE")     ? Kinds::Definition
                                                                 : Kinds::None;
    case 'M':
        return same_name(name, "MAPPED_ITEM") ? Kinds::Item : Kinds::None;
    case 'P':
        return same_name(name, "REPRESENTATION_MAP") ? Kinds::Map
               : same_name(name, "SHAPE_REPRESENTATION_RELATIONSHIP") ||
                       same_name(name, "REPRESENTATION_RELATIONSHIP") ||
                       same_name(name, "REPRESENTATION_RELATIONSHIP_WITH_TRANSFORMATION")
                   ? Kinds::Relation
                   : Kinds::None;
    case 'N':
        return !ends_with("REPRESENTATION") ? Kinds::None
               : same_name(name, "SHAPE_DEFINITION_REPRESENTATION") ||
                       same_name(name, "PROPERTY_DEFINITION_REPRESENTATION")
                   ? Kinds::Shape
               : same_name(name, "CONTEXT_DEPENDENT_SHAPE_REPRESENTATION") ? Kinds::Placed
                                                                           : Kinds::Items;
    case 'S':
        return ends_with("REPRESENTATION_WITH_PARAMETERS") ? Kinds::Items : Kinds::None;
    default:
        return Kinds::None;
    }
}

// The kind of a statement `#1=NAME(...)` or `#1=(NAME(...)NAME(...)...)`, and the record in it, which is somewhere
// behind the start of the statement where that opens a scope.
inline Kinds kind_of_statement(std::string_view &statement) {
    const char *p = statement.data();
    const char *const end = p + statement.size();
    for (;;) {
        if (p == end || *p != '#')
            return Kinds::None;
        statement.remove_prefix(size_t(p - statement.data()));
        for (++p; p < end && *p >= '0' && *p <= '9';)
            ++p;
        p21_detail::skip_ws(p, end);
        if (p == end || *p != '=')
            return Kinds::None;
        p21_detail::skip_ws(++p, end);
        if (p == end || *p != '&')
            break;
        p += 1 + word_at(p + 1, end).size(); // #1=&SCOPE #2=...
        p21_detail::skip_ws(p, end);
    }
    if (p < end && *p != '(')
        return kind_of(word_at(p, end));
    Kinds kind = Kinds::None; // of a complex record: what all of its names together say it is
    for (int depth = 0; p < end; ++p) {
        if (depth == 1)
            p21_detail::skip_ws(p, end);
        if (p == end)
            break;
        if (*p == '\'') {
            p = find(p + 1, end, '\'');
            if (p == end)
                break;
        } else if (*p == '(') {
            ++depth;
        } else if (*p == ')') {
            --depth;
        } else if (depth == 1) {
            const std::string_view name = word_at(p, end);
            const Kinds one = kind_of(name);
            if (one != Kinds::None && (kind == Kinds::None || kind == Kinds::Items))
                kind = one;
            p += std::max<size_t>(name.size(), 1) - 1;
        }
    }
    return kind;
}

// What a product or a shape consists of, once for each place.
using Parts = std::unordered_map<long, std::vector<long>>;

// Add what shapes get from others by a relation that places no part of an assembly. It may name the two in either
// order: the one nearer to a product, in `shapes`, has the other. Where both are as near, as two that have products,
// each has what the other one maps, and not what that one has by relations. The one related shape of another
// that is at a single place, as the solid beside the axes of most products, adds neither a place nor a level.
inline void add_related(const std::vector<std::pair<long, long>> &related,
                        const std::vector<std::pair<long, long>> &shapes, Parts &parts) {
    if (related.empty())
        return;
    Parts beside;
    for (const auto &[a, b] : related) {
        beside[a].push_back(b);
        beside[b].push_back(a);
    }
    std::unordered_map<long, size_t> steps_to; // from a product
    std::vector<long> next;
    const auto reach = [&](long id, size_t steps) {
        if (steps_to.try_emplace(id, steps).second)
            next.push_back(id);
    };
    const auto go_on = [&] { // from all in `next`, the nearest first
        for (size_t k = 0; k < next.size(); ++k) {
            const size_t steps = steps_to[next[k]] + 1;
            for (const Parts *of : {&std::as_const(beside), &std::as_const(parts)})
                if (const auto it = of->find(next[k]); it != of->end())
                    for (const long id : it->second)
                        reach(id, steps);
        }
        next.clear();
    };
    for (const auto &[of, shape] : shapes)
        reach(shape, 0);
    go_on();
    for (const auto &[a, b] : related) { // those that no product leads to
        reach(a, 0);
        go_on();
    }
    Parts has, had_by;
    std::vector<std::pair<long, long>> as_near;
    for (const auto &[a, b] : related) {
        const size_t of_a = steps_to[a], of_b = steps_to[b];
        if (of_a == of_b) {
            for (const auto &[to, from] : {std::pair{a, b}, std::pair{b, a}})
                if (parts.count(from))
                    as_near.emplace_back(to, from);
            continue;
        }
        const long whole = of_a < of_b ? a : b, part = of_a < of_b ? b : a;
        has[whole].push_back(part);
        had_by[part].push_back(whole);
    }
    // What a shape maps, apart from the shape: under the negative of its number, which no record has.
    for (const auto &[to, from] : as_near)
        parts.try_emplace(-from, parts[from]);
    for (const auto &[to, from] : as_near)
        parts[to].push_back(-from);
    // Those that are at more than one place, or may be, and all that have them.
    std::unordered_set<long> counts;
    for (const auto &[part, wholes] : had_by)
        if (parts.count(part))
            next.push_back(part);
    for (const auto &[whole, its] : has)
        if (its.size() > 1)
            next.push_back(whole);
    while (!next.empty()) {
        const long id = next.back();
        next.pop_back();
        if (!counts.insert(id).second)
            continue;
        if (const auto it = had_by.find(id); it != had_by.end())
            next.insert(next.end(), it->second.begin(), it->second.end());
    }
    for (const auto &[whole, its] : has)
        if (counts.count(whole))
            parts[whole].insert(parts[whole].end(), its.begin(), its.end());
}

} // namespace places_detail

// Why a kernel's reader can't be given the file; empty if it can. Goes through the text once, and reads only the
// records that the answer needs.
inline std::string too_many_places(std::string_view text) {
    using places_detail::Kinds;
    text = places_detail::data_of(text);
    std::vector<std::string_view> of_kind[size_t(Kinds::Items) + 1];
    places_detail::each_statement(text.data(), text.data() + text.size(), [&](std::string_view statement) {
        const Kinds kind = places_detail::kind_of_statement(statement);
        if (kind != Kinds::None)
            of_kind[size_t(kind)].push_back(statement);
        return true;
    });
    // Calls use(record, arguments) for each record of the kind: its own arguments, or those of `part` in a complex one.
    using Args = std::vector<Value>;
    const auto each = [&](Kinds kind, std::string_view part, auto use) {
        Instance in;
        for (const std::string_view statement : of_kind[size_t(kind)]) {
            if (!parse_statement(statement, in))
                continue;
            if (!in.complex)
                use(in, in.args);
            for (const auto &[name, args] : in.subs)
                if (places_detail::same_name(name, part))
                    use(in, args);
        }
    };
    const auto ref = [](const Args &args, size_t k) { return args.size() > k && args[k].is_ref() ? args[k].i : 0; };

    places_detail::Parts parts;
    each(Kinds::Assembly, "PRODUCT_DEFINITION_RELATIONSHIP",
         [&](const Instance &, const Args &args) { parts[ref(args, 3)].push_back(ref(args, 4)); });
    std::unordered_map<long, long> map_of; // a mapped item's
    each(Kinds::Item, "MAPPED_ITEM",
         [&](const Instance &in, const Args &args) { map_of[in.id] = ref(args, in.complex ? 0 : 1); });
    if (!map_of.empty()) {
        // The map is a level of its own: one of mapped items takes a kernel's reader twice the stack of an assembly.
        each(Kinds::Map, "REPRESENTATION_MAP",
             [&](const Instance &in, const Args &args) { parts[in.id] = {ref(args, 1)}; });
        each(Kinds::Items, "REPRESENTATION", [&](const Instance &in, const Args &args) {
            if (args.size() < 2 || args[1].kind != Kind::List)
                return;
            for (const Value &item : args[1].items)
                if (const auto map = item.is_ref() ? map_of.find(item.i) : map_of.end(); map != map_of.end())
                    if (parts.count(map->second))
                        parts[in.id].push_back(map->second);
        });
    }
    if (!map_of.empty() || !of_kind[size_t(Kinds::Relation)].empty()) {
        std::unordered_map<long, long> product; // that a PRODUCT_DEFINITION_SHAPE is of
        each(Kinds::Definition, "PROPERTY_DEFINITION",
             [&](const Instance &in, const Args &args) { product[in.id] = ref(args, 2); });
        std::vector<std::pair<long, long>> shapes; // of products
        each(Kinds::Shape, "PROPERTY_DEFINITION_REPRESENTATION", [&](const Instance &, const Args &args) {
            if (const auto of = product.find(ref(args, 0)); of != product.end())
                shapes.emplace_back(of->second, ref(args, 1));
        });
        std::unordered_set<long> placed; // the relations that are a place of an assembly's part
        each(Kinds::Placed, "CONTEXT_DEPENDENT_SHAPE_REPRESENTATION",
             [&](const Instance &, const Args &args) { placed.insert(ref(args, 0)); });
        std::vector<std::pair<long, long>> related;
        each(Kinds::Relation, "REPRESENTATION_RELATIONSHIP", [&](const Instance &in, const Args &args) {
            const long a = ref(args, 2), b = ref(args, 3);
            if (a && b && a != b && !placed.count(in.id))
                related.emplace_back(a, b);
        });
        places_detail::add_related(related, shapes, parts);
        for (const auto &[of, shape] : shapes)
            if (parts.count(shape)) // else it is the product itself, at one place
                parts[of].push_back(shape);
    }
    if (parts.empty())
        return {};

    struct Size {
        size_t places = 0, levels = 0; // no levels: it is being looked at
    };
    struct Open {
        long id;
        const std::vector<long> *parts;
        size_t next = 0;
        Size size;
    };
    std::unordered_map<long, Size> known;
    for (const auto &[whole, its] : parts) {
        std::vector<Open> open;
        if (known.try_emplace(whole).second)
            open.push_back({whole, &its, 0, {}});
        while (!open.empty()) {
            Open &now = open.back();
            if (now.next < now.parts->size()) {
                const long part = (*now.parts)[now.next];
                const auto of = parts.find(part);
                if (of != parts.end() && known.try_emplace(part).second) {
                    open.push_back({part, &of->second, 0, {}}); // and then this one again
                    continue;
                }
                const Size size = of == parts.end() ? Size{1, 1} : known[part]; // nothing yet if it closes a circle
                now.size.places = std::min(now.size.places + size.places, limits::MAX_PLACES + 1);
                now.size.levels = std::max(now.size.levels, size.levels);
                ++now.next;
                continue;
            }
            now.size.places = std::max<size_t>(now.size.places, 1); // also if it has nothing but such parts
            ++now.size.levels;
            if (now.size.places > limits::MAX_PLACES)
                return "the file places its parts more than " + std::to_string(limits::MAX_PLACES) + " times (#" +
                       std::to_string(std::abs(now.id)) + ")";
            if (now.size.levels > limits::MAX_ASSEMBLY_DEPTH)
                return "the file has assemblies in each other at more than " +
                       std::to_string(limits::MAX_ASSEMBLY_DEPTH) + " levels (#" + std::to_string(std::abs(now.id)) +
                       ")";
            known[now.id] = now.size;
            open.pop_back();
        }
    }
    return {};
}

} // namespace adacpp::step
