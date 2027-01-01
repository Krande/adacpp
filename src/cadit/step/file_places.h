#pragma once
// Whether a STEP file places its parts so often, or so deep in each other, that a CAD kernel's reader can't be given
// it. Such a reader works out each place of each part, and calls itself for each level: thirty assemblies that each
// have the next one twice take it days, and some thousand levels of one part are more than the stack holds. This looks
// at the file's text before, and only at the few kinds of record that place something.

#include <algorithm>
#include <functional>
#include <string>
#include <string_view>
#include <unordered_map>
#include <vector>

#include "../../geom/neutral/amount_limits.h"
#include "step_part21.h"

namespace adacpp::step {

// Calls `record` for each `#1=...NAME(...);` of the text whose type is `name`, or ends with it if `ending`.
template <class F> void each_record_of(std::string_view text, std::string_view name, bool ending, F record) {
    const std::boyer_moore_horspool_searcher search(name.begin(), name.end());
    const auto blank = [](char c) { return c == ' ' || c == '\t' || c == '\r' || c == '\n'; };
    const auto digit = [](char c) { return c >= '0' && c <= '9'; };
    for (size_t at = 0;;) {
        const auto found = std::search(text.begin() + at, text.end(), search);
        if (found == text.end())
            return;
        size_t from = size_t(found - text.begin()), to = from + name.size();
        at = to;
        while (to < text.size() && blank(text[to]))
            ++to;
        if (to == text.size() || text[to] != '(')
            continue;
        while (ending && from > 0 && ((text[from - 1] >= 'A' && text[from - 1] <= 'Z') || text[from - 1] == '_'))
            --from;
        while (from > 0 && blank(text[from - 1]))
            --from;
        if (from == 0 || text[from - 1] != '=')
            continue;
        --from;
        while (from > 0 && blank(text[from - 1]))
            --from;
        while (from > 0 && digit(text[from - 1]))
            --from;
        if (from == 0 || text[from - 1] != '#')
            continue;
        --from;
        for (bool quoted = false; to < text.size() && (quoted || text[to] != ';'); ++to)
            quoted ^= text[to] == '\'';
        Instance in;
        if (parse_statement(text.substr(from, to - from), in))
            record(in);
        at = to;
    }
}

// The text with a blank for each comment. Quoted text stays, whatever it has in it.
inline std::string without_comments(std::string_view text) {
    std::string out;
    out.reserve(text.size());
    size_t from = 0, at = 0; // what is kept next starts at `from`
    for (bool quoted = false; at < text.size(); ++at) {
        if (text[at] == '\'') {
            quoted = !quoted;
        } else if (text[at] == '/' && !quoted && at + 1 < text.size() && text[at + 1] == '*') {
            out.append(text.substr(from, at - from)).push_back(' ');
            from = std::min(text.find("*/", at + 2), text.size() - 2) + 2;
            at = from - 1;
        }
    }
    return out.append(text.substr(std::min(from, text.size())));
}

// Where the data of the file begins: at a DATA that is neither in quoted text nor in a comment, and starts a statement.
// The start of the text if there is none.
inline size_t start_of_data(std::string_view text) {
    const char *const end = text.data() + text.size();
    bool quoted = false;
    char before = ';'; // the last one that is neither a blank nor in a comment
    for (const char *p = text.data(); p < end;) {
        if (!quoted)
            p21_detail::skip_ws(p, end); // and comments
        if (p == end)
            break;
        const size_t at = size_t(p - text.data());
        if (!quoted && before == ';' && text.substr(at, 4) == "DATA") {
            const char *next = p + 4;
            p21_detail::skip_ws(next, end);
            if (next < end && (*next == ';' || *next == '('))
                return at;
        }
        quoted ^= *p == '\'';
        before = *p++;
    }
    return 0;
}

// Why a kernel's reader can't be given the file; empty if it can.
inline std::string too_many_places(std::string_view text) {
    // Many files have comments in the header, which places nothing. Next to none has one after it, or a quoted one:
    // only that needs a copy.
    text.remove_prefix(start_of_data(text));
    std::string plain;
    if (text.find("/*") != text.npos) {
        plain = without_comments(text);
        text = plain;
    }
    std::unordered_map<long, std::vector<long>> parts; // what a product or a shape consists of, once for each place
    const auto ref = [](const Instance &in, size_t k) {
        return in.args.size() > k && in.args[k].is_ref() ? in.args[k].i : 0;
    };
    each_record_of(text, "NEXT_ASSEMBLY_USAGE_OCCURRENCE", false,
                   [&](const Instance &in) { parts[ref(in, 3)].push_back(ref(in, 4)); });
    std::unordered_map<long, long> source; // of a mapped item: its map, and of that the shape
    each_record_of(text, "MAPPED_ITEM", false, [&](const Instance &in) { source[in.id] = ref(in, 1); });
    if (!source.empty()) {
        // The map is a level of its own: one of mapped items takes a kernel's reader twice the stack of an assembly.
        each_record_of(text, "REPRESENTATION_MAP", false, [&](const Instance &in) {
            source[in.id] = ref(in, 1);
            parts[in.id] = {ref(in, 1)};
        });
        std::unordered_map<long, long> product; // of a PRODUCT_DEFINITION_SHAPE
        each_record_of(text, "PRODUCT_DEFINITION_SHAPE", false,
                       [&](const Instance &in) { product[in.id] = ref(in, 2); });
        each_record_of(text, "REPRESENTATION", true, [&](const Instance &in) {
            if (in.type == "SHAPE_DEFINITION_REPRESENTATION") {
                if (const auto of = product.find(ref(in, 0)); of != product.end())
                    parts[of->second].push_back(ref(in, 1));
            } else if (in.args.size() > 1 && in.args[1].kind == Kind::List) {
                for (const Value &item : in.args[1].items)
                    if (const auto map = item.is_ref() ? source.find(item.i) : source.end(); map != source.end())
                        if (source.count(map->second))
                            parts[in.id].push_back(map->second);
            }
        });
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
                const Size size = of == parts.end() ? Size{1, 1} : known[part]; // nothing if it closes a circle
                now.size.places = std::min(now.size.places + size.places, limits::MAX_PLACES + 1);
                now.size.levels = std::max(now.size.levels, size.levels);
                ++now.next;
                continue;
            }
            ++now.size.levels;
            if (now.size.places > limits::MAX_PLACES)
                return "the file places its parts more than " + std::to_string(limits::MAX_PLACES) + " times (#" +
                       std::to_string(now.id) + ")";
            if (now.size.levels > limits::MAX_ASSEMBLY_DEPTH)
                return "the file has assemblies in each other at more than " +
                       std::to_string(limits::MAX_ASSEMBLY_DEPTH) + " levels (#" + std::to_string(now.id) + ")";
            known[now.id] = now.size;
            open.pop_back();
        }
    }
    return {};
}

} // namespace adacpp::step
