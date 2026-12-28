// What the solids read from an IFC file no longer tell: the reader makes a polygon of every outline and a single colour
// of every product, so whether an outline is one in the source, and whether all items have that colour, is looked up in
// the source's own records.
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

    // Whether the product's body is an extrusion, or several, whose outlines consist of straight lines. False for all
    // that isn't known to be that.
    bool straight_extrusion(long product) {
        const std::vector<long> items = body_items(product);
        bool all = !items.empty();
        for (const long i : items)
            all = all && straight_solid(i);
        records_.clear();
        return all;
    }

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
    // Whether the arguments from `k` up to `end` are absent or 0.
    static bool nothing(const Instance *in, size_t k, size_t end) {
        for (; k < in->args.size() && k < end; ++k)
            if (!in->args[k].is_null() && in->args[k].kind != Kind::Star &&
                !((in->args[k].kind == Kind::Real || in->args[k].kind == Kind::Int) && in->args[k].as_double() == 0.0))
                return false;
        return true;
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

    bool straight_solid(long id, int depth = 0) {
        const Instance *in = record(id);
        if (depth > DEEPEST)
            return false;
        if (is(in, "IFCMAPPEDITEM")) {
            const std::vector<long> items = mapped_items(in);
            bool all = !items.empty();
            for (const long i : items)
                all = all && straight_solid(i, depth + 1);
            return all;
        }
        if (is(in, "IFCCSGSOLID"))
            return straight_solid(ref(in, 0), depth + 1);
        return is(in, "IFCBLOCK") || (is(in, "IFCEXTRUDEDAREASOLID") && straight_profile(ref(in, 0)));
    }
    bool straight_profile(long id, int depth = 0) {
        const Instance *in = record(id);
        if (depth > DEEPEST)
            return false;
        if (is(in, "IFCRECTANGLEPROFILEDEF"))
            return true;
        // these have their radii, and the slopes that the reader leaves out, after their widths
        if (is(in, "IFCROUNDEDRECTANGLEPROFILEDEF"))
            return nothing(in, 5, 6);
        if (is(in, "IFCISHAPEPROFILEDEF") || is(in, "IFCUSHAPEPROFILEDEF"))
            return nothing(in, 7, 10);
        if (is(in, "IFCTSHAPEPROFILEDEF"))
            return nothing(in, 7, 12);
        if (is(in, "IFCRECTANGLEHOLLOWPROFILEDEF"))
            return nothing(in, 6, 8);
        if (is(in, "IFCDERIVEDPROFILEDEF"))
            return straight_profile(ref(in, 2), depth + 1);
        if (is(in, "IFCARBITRARYCLOSEDPROFILEDEF"))
            return straight_curve(ref(in, 2));
        if (is(in, "IFCARBITRARYPROFILEDEFWITHVOIDS")) {
            bool all = straight_curve(ref(in, 2));
            for (const long hole : refs(in, 3))
                all = all && straight_curve(hole);
            return all;
        }
        return false;
    }
    bool straight_curve(long id, int depth = 0) {
        const Instance *in = record(id);
        if (depth > DEEPEST)
            return false;
        if (is(in, "IFCPOLYLINE"))
            return true;
        if (is(in, "IFCINDEXEDPOLYCURVE")) {
            const Value *segments = arg(in, 1);
            if (segments && segments->is_list())
                for (const Value &s : segments->items)
                    if (s.kind == Kind::Keyword && !adacpp::ifc_read::iequals(s.s, "IFCLINEINDEX"))
                        return false;
            return true;
        }
        if (is(in, "IFCCOMPOSITECURVE")) {
            const std::vector<long> segments = refs(in, 0);
            bool all = !segments.empty();
            for (const long s : segments)
                all = all && straight_curve(ref(record(s), 2), depth + 1);
            return all;
        }
        return is(in, "IFCTRIMMEDCURVE") && is(record(ref(in, 0)), "IFCLINE");
    }

    long other_colours_of(adacpp::ifc_read::IfcResolver &r, long item, const std::array<float, 4> &rgba,
                          int depth = 0) {
        constexpr int ITSELF = DEEPEST; // so deep that the reader doesn't look in what the item consists of
        std::array<float, 4> own{};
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
