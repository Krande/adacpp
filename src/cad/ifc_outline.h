// What the solids read from an IFC file no longer tell: the reader gives every product a single colour, so whether all
// its items have that one is looked up in the source's own records.
#pragma once

#include <array>
#include <string>
#include <string_view>
#include <unordered_map>
#include <utility>
#include <vector>

#include "../cadit/step/step_part21.h"
#include "../cadit/step/step_reader.h"
#include "ifc_reader.h"

namespace adacpp::brep_convert {

class IfcSource {
public:
    explicit IfcSource(const adacpp::step::StreamIndex &idx) : idx_(idx) {}

    // How many items of the product have a colour that isn't `rgba`.
    long other_colours(adacpp::ifc_read::IfcResolver &r, long product, const std::array<float, 4> &rgba) {
        long n = 0;
        for (const long i : body_items(product))
            n += other_colours_of(r, i, rgba);
        records_.clear();
        return n;
    }

private:
    using Instance = adacpp::step::Instance;
    using Value = adacpp::step::Value;
    using Kind = adacpp::step::Kind;
    static constexpr int DEEPEST = 16; // of records that refer to each other

    const adacpp::step::StreamIndex &idx_;
    std::string scratch_;
    std::unordered_map<long, std::pair<std::string, Instance>> records_; // of one product

    const Instance *record(long id) {
        if (id <= 0)
            return nullptr;
        if (const auto it = records_.find(id); it != records_.end())
            return &it->second.second;
        const std::string_view text = idx_.statement_bytes(id, scratch_);
        auto &[own, parsed] = records_[id];
        own.assign(text);
        if (own.empty() || !adacpp::step::parse_statement(own, parsed))
            parsed = {};
        return &parsed;
    }
    static bool is(const Instance *in, const char *type) {
        return in && adacpp::ifc_read::iequals(in->type, type);
    }
    static const Value *arg(const Instance *in, size_t k) {
        return in && k < in->args.size() ? &in->args[k] : nullptr;
    }
    static long ref(const Instance *in, size_t k) {
        const Value *v = arg(in, k);
        return v && v->is_ref() ? v->i : 0;
    }
    static std::vector<long> refs(const Instance *in, size_t k) {
        std::vector<long> out;
        if (const Value *v = arg(in, k); v && v->is_list())
            for (const Value &e : v->items)
                if (e.is_ref())
                    out.push_back(e.i);
        return out;
    }

    // The items of the representations that the reader takes for the body.
    std::vector<long> body_items(long product) {
        std::vector<long> out;
        for (const long rep : refs(record(ref(record(product), 6)), 2)) {
            const Instance *sr = record(rep);
            if (const Value *name = arg(sr, 1); name && name->kind == Kind::Str)
                if (name->s == "Axis" || name->s == "FootPrint" || name->s == "Annotation" || name->s == "Profile" ||
                    name->s == "Plan" || name->s == "Box")
                    continue;
            const std::vector<long> items = refs(sr, 3);
            out.insert(out.end(), items.begin(), items.end());
        }
        return out;
    }
    std::vector<long> mapped_items(const Instance *item) {
        return refs(record(ref(record(ref(item, 0)), 1)), 3);
    }

    long other_colours_of(adacpp::ifc_read::IfcResolver &r, long item, const std::array<float, 4> &rgba,
                          int depth = 0) {
        constexpr int ITSELF = DEEPEST; // so deep that the reader doesn't look in what the item consists of
        std::array<float, 4> own{};
        if (r.colour_maps().painted(item))
            return 0; // its faces have colours of their own, and the item's shows nowhere
        const Instance *in = record(item);
        if (is(in, "IFCMAPPEDITEM") && !r.find_item_colour(item, own, ITSELF)) {
            long n = 0;
            if (depth <= DEEPEST)
                for (const long i : mapped_items(in))
                    n += other_colours_of(r, i, rgba, depth + 1);
            return n;
        }
        return r.find_item_colour(item, own) && own != rgba;
    }
};

} // namespace adacpp::brep_convert
