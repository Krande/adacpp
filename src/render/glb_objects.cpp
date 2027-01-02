#include "glb_objects.h"

#include <algorithm>
#include <cstdint>
#include <string>
#include <tuple>

#include "glb_parse.h"

namespace adacpp::render::detail {

void ObjectTable::add_hierarchy(std::vector<NamedObject> hierarchy) {
    objects_.reserve(objects_.size() + hierarchy.size());
    index_.reserve(index_.size() + hierarchy.size());
    std::vector<int32_t> at(hierarchy.size());
    for (size_t i = 0; i < hierarchy.size(); ++i) {
        at[i] = by_id(hierarchy[i].id);
        objects_[at[i]].name = std::move(hierarchy[i].name);
    }
    for (size_t i = 0; i < hierarchy.size(); ++i)
        if (auto it = index_.find(hierarchy[i].parent); it != index_.end() && it->second != at[i])
            objects_[at[i]].parent = it->second;
    sort_by_id_ = true;
}

int32_t ObjectTable::by_id(const std::string &id) {
    auto [it, fresh] = index_.try_emplace(id, int32_t(objects_.size()));
    if (fresh) {
        GlbObject o;
        o.id = o.name = id;
        objects_.push_back(std::move(o));
    }
    return it->second;
}

int32_t ObjectTable::for_node(const tinygltf::Model &model, int node_index, int32_t parent) {
    auto [it, fresh] = index_.try_emplace(std::to_string(node_index), int32_t(objects_.size()));
    if (fresh) {
        const auto &node = model.nodes.at(node_index);
        GlbObject o;
        o.id = it->first;
        o.name = !node.name.empty() || node.mesh < 0 ? node.name : model.meshes[node.mesh].name;
        o.parent = parent;
        objects_.push_back(std::move(o));
    }
    return it->second;
}

void ObjectTable::add_segment(int32_t object, uint32_t instance, uint32_t segment, const float bounds[6],
                              uint32_t triangles) {
    GlbObject &o = objects_[object];
    o.segments.push_back({instance, segment});
    o.triangles += triangles;
    for (int k = 0; k < 3; ++k) {
        o.bounds[k] = std::min(o.bounds[k], bounds[k]);
        o.bounds[3 + k] = std::max(o.bounds[3 + k], bounds[3 + k]);
    }
}

void ObjectTable::finish(GlbLoadResult &res) {
    const size_t n = objects_.size();
    std::vector<int32_t> order(n);
    for (size_t i = 0; i < n; ++i)
        order[i] = int32_t(i);
    if (sort_by_id_) {
        std::vector<IdKey> keys;
        keys.reserve(n);
        for (const GlbObject &o : objects_)
            keys.push_back(id_key(o.id));
        std::sort(order.begin(), order.end(), [&](int32_t a, int32_t b) {
            return keys[a] != keys[b] ? keys[a] < keys[b] : objects_[a].id < objects_[b].id;
        });
    }
    std::vector<std::vector<int32_t>> children(n);
    std::vector<int32_t> roots;
    for (int32_t i : order)
        (objects_[i].parent >= 0 ? children[objects_[i].parent] : roots).push_back(i);
    std::vector<int32_t> place(n, -1), stack;
    int32_t next = 0;
    auto descend = [&](int32_t root) {
        stack.assign(1, root);
        while (!stack.empty()) {
            const int32_t i = stack.back();
            stack.pop_back();
            if (place[i] >= 0)
                continue;
            place[i] = next++;
            for (auto c = children[i].rbegin(); c != children[i].rend(); ++c)
                stack.push_back(*c);
        }
    };
    for (int32_t r : roots)
        descend(r);
    // What no root reaches is a cycle of parents: cut it at its first object.
    for (int32_t i : order)
        if (place[i] < 0) {
            objects_[i].parent = -1;
            descend(i);
        }
    res.objects.resize(n);
    for (size_t i = 0; i < n; ++i) {
        GlbObject &o = objects_[i];
        if (o.parent >= 0)
            o.parent = place[o.parent];
        res.objects[place[i]] = std::move(o);
    }
    // Children sit after their parent: one pass from the end sums every subtree into its root.
    for (size_t i = n; i-- > 0;) {
        const GlbObject &o = res.objects[i];
        if (o.parent < 0)
            continue;
        GlbObject &up = res.objects[o.parent];
        up.triangles += o.triangles;
        for (int k = 0; k < 3; ++k) {
            up.bounds[k] = std::min(up.bounds[k], o.bounds[k]);
            up.bounds[3 + k] = std::max(up.bounds[3 + k], o.bounds[3 + k]);
        }
    }
    for (GlbGeometry &g : res.loaded)
        for (int32_t &object : g.segment_objects)
            if (object >= 0)
                object = place[object];
    objects_.clear();
    index_.clear();
}

ObjectTable::IdKey ObjectTable::id_key(const std::string &id) {
    const bool digits = !id.empty() && std::all_of(id.begin(), id.end(), [](char c) { return c >= '0' && c <= '9'; });
    uint64_t start = 0;
    for (size_t i = 0; i < 8; ++i)
        start = start << 8 | (i < id.size() ? uint8_t(id[i]) : 0u);
    return {digits ? id.size() : SIZE_MAX, start};
}

namespace {
constexpr uint64_t kMaxRangeOverlap = 64;
}

std::vector<NamedObject> hierarchy_from_extras(const tinygltf::Value &hierarchy) {
    const auto text = [](const tinygltf::Value &v) -> std::string {
        if (v.IsString())
            return v.Get<std::string>();
        if (v.IsInt())
            return std::to_string(v.Get<int>());
        if (v.IsReal())
            return std::to_string(int64_t(std::clamp(v.Get<double>(), -9e18, 9e18)));
        return {};
    };
    std::vector<NamedObject> out;
    for (const auto &[id, v] : hierarchy.Get<tinygltf::Value::Object>()) {
        if (!v.IsArray() || v.ArrayLen() < 1)
            out.push_back({id, id, {}});
        else
            out.push_back({id, text(v.Get(0)), v.ArrayLen() > 1 ? text(v.Get(1)) : std::string()});
    }
    return out;
}

std::vector<DrawRange> ranges_from_extras(const tinygltf::Value &ranges) {
    // tinygltf keeps an integer as an int: one above 2^31 has wrapped, and wraps back here.
    const auto num = [](const tinygltf::Value &x) {
        return x.IsInt()    ? uint32_t(x.Get<int>())
               : x.IsReal() ? uint32_t(std::clamp(x.Get<double>(), 0.0, double(UINT32_MAX)))
                            : 0u;
    };
    std::vector<DrawRange> out;
    for (const auto &[id, v] : ranges.Get<tinygltf::Value::Object>()) // empty for a value of another type
        if (v.IsArray() && v.ArrayLen() >= 2)
            out.push_back({num(v.Get(0)), num(v.Get(1)), id});
    return out;
}

std::vector<RangeSegment> segments_from_ranges(const std::vector<DrawRange> &ranges, size_t index_count,
                                               ObjectTable &objects) {
    std::vector<const DrawRange *> rs;
    rs.reserve(ranges.size());
    for (const DrawRange &r : ranges)
        rs.push_back(&r);
    std::sort(rs.begin(), rs.end(), [](const DrawRange *a, const DrawRange *b) {
        return std::tie(a->start, a->count, a->id) < std::tie(b->start, b->count, b->id);
    });
    std::vector<RangeSegment> out;
    uint32_t cursor = 0;
    uint64_t covered = 0;
    for (const DrawRange *range : rs) {
        const DrawRange &r = *range;
        if (r.start >= index_count || r.count == 0)
            continue;
        if (r.start > cursor)
            out.push_back({cursor, r.start - cursor, -1});
        const uint32_t c = std::min<uint32_t>(r.count, uint32_t(index_count) - r.start);
        // Ranges may overlap, but each is worked through on its own: not without limit.
        covered += c;
        if (covered / kMaxRangeOverlap > index_count)
            throw GlbError("the draw ranges cover the " + std::to_string(index_count) + " indices more than " +
                           std::to_string(kMaxRangeOverlap) + " times over");
        out.push_back({r.start, c, objects.by_id(r.id)});
        cursor = std::max(cursor, r.start + c);
    }
    if (!out.empty() && cursor < index_count)
        out.push_back({cursor, uint32_t(index_count) - cursor, -1});
    return out;
}

} // namespace adacpp::render::detail
