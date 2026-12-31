// The colours that an IfcIndexedColourMap gives the single faces of a tessellated face set.
//
//   IfcIndexedColourMap(MappedTo, Opacity, Colours, ColourIndex)
//
// ColourIndex has one 1-based index into the IfcColourRgbList `Colours` for each face of the face set `MappedTo`.
// Opacity holds for all faces: 1 is opaque, the opposite of a surface style's Transparency. A face set doesn't name its
// map, so the maps are looked for once in the whole file (ColourMaps::note).
//
// A map is used whole or not at all: one that doesn't fit its faces leaves them as without it, and is counted.
#pragma once

#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <map>
#include <memory>
#include <optional>
#include <string>
#include <string_view>
#include <unordered_map>
#include <utility>
#include <vector>

#include "../cadit/step/step_part21.h"
#include "../cadit/step/step_reader.h" // StreamIndex
#include "../geom/neutral/ngeom_topology.h"

namespace adacpp::ifc_read {

using Rgba = std::array<float, 4>;

inline void set_face_colour(ngeom::FaceSurfaceN &f, const Rgba &c) {
    f.has_color = true;
    f.cr = c[0];
    f.cg = c[1];
    f.cb = c[2];
    f.ca = c[3];
}

// One map, read.
struct IndexedColours {
    const char *fault = nullptr; // why it can't be used
    std::vector<Rgba> palette;
    std::vector<uint32_t> of_face; // in `palette`

    void paint(ngeom::FaceSurfaceN &f, size_t face) const {
        if (face < of_face.size())
            set_face_colour(f, palette[of_face[face]]);
    }
};

namespace colour_map_detail {
using adacpp::step::Instance;
using adacpp::step::Kind;
using adacpp::step::Value;

inline bool is_number(const Value &v) {
    return v.kind == Kind::Real || v.kind == Kind::Int;
}
// A ratio, with the rounding of a writer's text allowed for.
inline const char *ratio(const Value &v, float &out) {
    if (!is_number(v) || !std::isfinite(v.as_double()))
        return "not-a-number";
    const double x = v.as_double();
    if (x < -1e-6 || x > 1.0 + 1e-6)
        return "value-out-of-range";
    out = (float) std::clamp(x, 0.0, 1.0);
    return nullptr;
}
inline const char *read(const Instance &map, const Instance &list, size_t faces, IndexedColours &out) {
    if (map.args.size() < 4 || !map.args[3].is_list())
        return "no-indices";
    float opacity = 1.0f;
    if (const Kind k = map.args[1].kind; k != Kind::Null && k != Kind::Star)
        if (const char *why = ratio(map.args[1], opacity))
            return why;
    if (list.args.empty() || !list.args[0].is_list() || list.args[0].items.empty())
        return "no-colours";
    for (const Value &rgb : list.args[0].items) {
        if (!rgb.is_list() || rgb.items.size() != 3)
            return "not-a-colour";
        Rgba c{0, 0, 0, opacity};
        for (size_t k = 0; k < 3; ++k)
            if (const char *why = ratio(rgb.items[k], c[k]))
                return why;
        out.palette.push_back(c);
    }
    const std::vector<Value> &index = map.args[3].items;
    if (index.size() != faces)
        return "face-count";
    out.of_face.reserve(faces);
    for (const Value &v : index) {
        if (v.kind != Kind::Int)
            return "not-a-number";
        if (v.i < 1 || (size_t) v.i > out.palette.size())
            return "index-out-of-range";
        out.of_face.push_back((uint32_t) (v.i - 1));
    }
    return nullptr;
}
} // namespace colour_map_detail

// The maps of a file, by the face set that each is for.
class ColourMaps {
public:
    bool empty() const {
        return of_.empty();
    }
    // An IfcIndexedColourMap of the file. Only its first attribute is looked at: the indices can be many.
    void note(const adacpp::step::StreamIndex &idx, long map) {
        std::string scratch;
        const std::string_view head = idx.statement_prefix(map, 96, scratch);
        long face_set = 0;
        size_t at = head.find('(');
        at = at == head.npos ? at : head.find_first_not_of(" \t\r\n", at + 1);
        if (at != head.npos && head[at] == '#')
            for (++at; at < head.size() && head[at] >= '0' && head[at] <= '9'; ++at)
                face_set = face_set * 10 + (head[at] - '0');
        if (face_set == 0 || at >= head.size()) { // a comment before it, or much space
            adacpp::step::Instance in;
            const bool read = adacpp::step::parse_statement(idx.statement_bytes(map, scratch), in);
            face_set = read && !in.args.empty() && in.args[0].is_ref() ? in.args[0].i : 0;
        }
        if (face_set <= 0)
            faults_.emplace(map, "no-face-set");
        else if (!of_.emplace(face_set, map).second)
            faults_.emplace(map, "second-of-a-face-set");
    }
    // Before each product.
    void start_product() {
        painted_.clear();
    }
    // The colours of a face set with `faces` faces; null if it has no map, or none that can be used. Valid until the
    // next call.
    const IndexedColours *of(const adacpp::step::StreamIndex &idx, long face_set, size_t faces) {
        if (of_.empty())
            return nullptr;
        const auto it = of_.find(face_set);
        if (it == of_.end())
            return nullptr;
        // The last one is kept: a face set is resolved again for each product and each range of faces that has it.
        if (!last_ || last_->first != it->second)
            last_.emplace(it->second, read(idx, it->second, faces));
        if (last_->second.fault) {
            faults_.emplace(it->second, last_->second.fault);
            return nullptr;
        }
        painted_.emplace(face_set, it->second);
        return &last_->second;
    }
    // Whether the item is a face set of the current product whose faces have the colours of its map.
    bool painted(long item) const {
        return painted_.count(item) != 0;
    }
    bool any_painted() const {
        return !painted_.empty();
    }
    // The output has no place for the colours of the current product's faces.
    void lose(const char *why) {
        for (const auto &[face_set, map] : painted_)
            faults_.emplace(map, why);
    }

    // The maps that aren't in the output, each with the reason met first.
    const std::map<long, const char *> &faults() const {
        return faults_;
    }

    void copy_from(const ColourMaps &m) {
        of_ = m.of_;
    }
    void save(adacpp::step::binio::Out &o) const {
        o.map(of_);
    }
    void load(adacpp::step::binio::In &in) {
        in.map(of_);
    }

private:
    std::unordered_map<long, long> of_; // face set -> map
    std::map<long, const char *> faults_;
    std::map<long, long> painted_; // the part of of_ that the current product uses
    std::optional<std::pair<long, IndexedColours>> last_;

    static IndexedColours read(const adacpp::step::StreamIndex &idx, long map, size_t faces) {
        // Not by the reader's cache: the parsed indices take many times the room of the colours.
        IndexedColours out;
        adacpp::step::Instance in, list;
        std::string text, list_text;
        if (!adacpp::step::parse_statement(idx.statement_bytes(map, text), in) || in.args.size() < 3)
            out.fault = "unreadable";
        else if (!in.args[2].is_ref() ||
                 !adacpp::step::parse_statement(idx.statement_bytes(in.args[2].i, list_text), list))
            out.fault = "no-colours";
        else
            out.fault = colour_map_detail::read(in, list, faces, out);
        return out;
    }
};

// "IFCINDEXEDCOLOURMAP:face-count" -> 2: the maps of ColourMaps::faults() by their reason.
inline std::map<std::string, long> count_colour_faults(const std::map<long, const char *> &faults) {
    std::map<std::string, long> n;
    for (const auto &[map, why] : faults)
        ++n[std::string("IFCINDEXEDCOLOURMAP:") + why];
    return n;
}

// Name them on stderr, if there are any, for a caller that returns no dict.
inline void report_colour_faults(const std::map<long, const char *> &faults, const char *output) {
    std::string kinds;
    for (const auto &[kind, n] : count_colour_faults(faults))
        kinds += (kinds.empty() ? "" : ", ") + std::to_string(n) + " " + kind;
    if (!kinds.empty())
        std::fprintf(stderr, "[IFC-NOT-KEPT] the colours of %zu face sets are NOT in %s: %s\n", faults.size(), output,
                     kinds.c_str());
}

enum class FaceColours {
    None, // no face has a colour of its own
    Some,
    All,
};

// Whether the faces that the body shows have colours of their own; a cutter's don't count. If `settle`, and all have
// the same one, it becomes that of the body: None then.
inline FaceColours face_colours_of(ngeom::NgeomRoot &root, bool settle) {
    std::vector<std::vector<std::shared_ptr<ngeom::FaceSurfaceN>> *> shown{&root.faces};
    std::vector<ngeom::BooleanN *> open; // a tree of booleans can be too deep for a function that calls itself
    if (root.boolean)
        open.push_back(root.boolean.get());
    bool other = false; // something is shown that isn't made of faces
    while (!open.empty()) {
        ngeom::BooleanN *b = open.back();
        open.pop_back();
        for (ngeom::SolidItemN *side : {&b->a, &b->b}) {
            if (side == &b->b && b->op == 0)
                continue;
            if (side->boolean)
                open.push_back(side->boolean.get());
            else if (!side->faces.empty())
                shown.push_back(&side->faces);
            else
                other = true;
        }
    }
    const ngeom::FaceSurfaceN *first = nullptr;
    bool plain = other, mixed = false;
    for (const auto *faces : shown)
        for (const auto &f : *faces) {
            if (!f)
                continue;
            if (!f->has_color)
                plain = true;
            else if (!first)
                first = f.get();
            else
                mixed |= f->cr != first->cr || f->cg != first->cg || f->cb != first->cb || f->ca != first->ca;
        }
    if (!first)
        return FaceColours::None;
    if (plain || mixed || !settle)
        return plain ? FaceColours::Some : FaceColours::All;
    root.has_color = true;
    root.cr = first->cr;
    root.cg = first->cg;
    root.cb = first->cb;
    root.ca = first->ca;
    for (const auto *faces : shown)
        for (const auto &f : *faces)
            if (f)
                f->has_color = false;
    return FaceColours::None;
}

} // namespace adacpp::ifc_read
