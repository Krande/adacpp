#include <algorithm>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <memory>
#include <set>
#include <stdexcept>
#include <string>
#include <string_view>
#include <unordered_set>
#include <utility>
#include <vector>

// tinygltf's implementation is compiled here, by the first include of glb_gltf.h.
#define TINYGLTF_IMPLEMENTATION
#ifndef __EMSCRIPTEN__
#define STB_IMAGE_IMPLEMENTATION
#endif
#include "glb_gltf.h"

#ifdef ADACPP_RENDER_DRACO
#include <draco/compression/decode.h>
#include <draco/core/decoder_buffer.h>
#include <draco/mesh/mesh.h>
#endif

#include <meshoptimizer.h>

#include "../diff/glb_checks.h"
#include "glb_parse.h"

namespace adacpp::render::detail {

namespace {

// A value inside JSON text, found by skipping over what is in the way: the scene extras of a large model
// run to megabytes, and a host wants them as they were written, not parsed and written again.
struct JsonSpan {
    const char *begin = nullptr, *end = nullptr;
    explicit operator bool() const {
        return begin != nullptr;
    }
};

const char *json_skip_space(const char *p, const char *end) {
    while (p < end && (*p == ' ' || *p == '\t' || *p == '\n' || *p == '\r'))
        ++p;
    return p;
}

// `p` at the opening quote; the position after the closing one, or null.
const char *json_skip_string(const char *p, const char *end) {
    for (++p; p < end; ++p) {
        if (*p == '\\')
            ++p;
        else if (*p == '"')
            return p + 1;
    }
    return nullptr;
}

// The position after the value starting at `p`, or null when the text ends inside it.
const char *json_skip_value(const char *p, const char *end) {
    if (p >= end)
        return nullptr;
    if (*p == '"')
        return json_skip_string(p, end);
    if (*p != '{' && *p != '[') {
        while (p < end && *p != ',' && *p != '}' && *p != ']' && *p != ' ' && *p != '\t' && *p != '\n' && *p != '\r')
            ++p;
        return p;
    }
    int depth = 0;
    while (p < end) {
        if (*p == '"') {
            p = json_skip_string(p, end);
            if (!p)
                return nullptr;
            continue;
        }
        if (*p == '{' || *p == '[')
            ++depth;
        else if ((*p == '}' || *p == ']') && --depth == 0)
            return p + 1;
        ++p;
    }
    return nullptr;
}

JsonSpan json_member(JsonSpan object, std::string_view key) {
    if (!object || object.end - object.begin < 2 || *object.begin != '{')
        return {};
    const char *p = object.begin + 1, *end = object.end;
    while (true) {
        p = json_skip_space(p, end);
        if (p >= end || *p != '"')
            return {};
        const char *key_end = json_skip_string(p, end);
        if (!key_end)
            return {};
        const bool match = std::string_view(p + 1, size_t(key_end - p - 2)) == key;
        p = json_skip_space(key_end, end);
        if (p >= end || *p != ':')
            return {};
        const char *value = json_skip_space(p + 1, end);
        p = json_skip_value(value, end);
        if (!p)
            return {};
        if (match)
            return {value, p};
        p = json_skip_space(p, end);
        if (p >= end || *p != ',')
            return {};
        ++p;
    }
}

// Element `index` of an array, up to the array's end: where the element itself ends takes a pass over it, and whoever
// looks for a member in it finds out.
JsonSpan json_element(JsonSpan array, size_t index) {
    if (!array || array.end - array.begin < 2 || *array.begin != '[')
        return {};
    const char *p = array.begin + 1, *end = array.end;
    for (size_t i = 0;; ++i) {
        const char *value = json_skip_space(p, end);
        if (value >= end || *value == ']')
            return {};
        if (i == index)
            return {value, end};
        p = json_skip_value(value, end);
        if (!p)
            return {};
        p = json_skip_space(p, end);
        if (p >= end || *p != ',')
            return {};
        ++p;
    }
}

} // namespace

const tinygltf::Accessor &accessor_at(const tinygltf::Model &model, int index) {
    if (index < 0 || size_t(index) >= model.accessors.size())
        throw GlbError("accessor " + std::to_string(index) + " is named, of " + std::to_string(model.accessors.size()));
    return model.accessors[index];
}

namespace {

// The bytes of a bufferView, checked against its buffer.
std::pair<const uint8_t *, size_t> view_bytes(const tinygltf::Model &model, int index) {
    if (index < 0 || size_t(index) >= model.bufferViews.size())
        throw GlbError("bufferView " + std::to_string(index) + " is named, of " +
                       std::to_string(model.bufferViews.size()));
    const auto &view = model.bufferViews[index];
    if (view.buffer < 0 || size_t(view.buffer) >= model.buffers.size())
        throw GlbError("bufferView " + std::to_string(index) + " is in buffer " + std::to_string(view.buffer) +
                       ", of " + std::to_string(model.buffers.size()));
    const auto &data = model.buffers[view.buffer].data;
    try {
        gdiff::check_view(view.byteOffset, view.byteLength, data.size(), "buffer", "buffer");
    } catch (const std::runtime_error &e) {
        throw GlbError("bufferView " + std::to_string(index) + ", buffer " + std::to_string(view.buffer) + ": " +
                       e.what());
    }
    return {data.data() + view.byteOffset, view.byteLength};
}

// Where an accessor's elements are, every one of them inside its bufferView and that inside its buffer.
struct Elements {
    const uint8_t *data = nullptr;
    size_t count = 0, stride = 0;
    int comps = 0;
};

Elements accessor_elements(const tinygltf::Model &model, int index) {
    const auto &acc = accessor_at(model, index);
    Elements e;
    if (acc.count == 0)
        return e;
    try {
        const int csize = tinygltf::GetComponentSizeInBytes(acc.componentType);
        e.comps = tinygltf::GetNumComponentsInType(acc.type);
        if (csize <= 0 || e.comps <= 0)
            throw GlbError("unsupported component type " + std::to_string(acc.componentType));
        if (acc.bufferView < 0)
            throw GlbError("it has no bufferView (zero-filled and sparse-only accessors are not supported)");
        const auto [bytes, size] = view_bytes(model, acc.bufferView);
        const size_t elem = size_t(e.comps) * size_t(csize), given = model.bufferViews[acc.bufferView].byteStride;
        e.stride = given ? given : elem;
        gdiff::check_elements(acc.byteOffset, acc.count, elem, e.stride, size);
        e.data = bytes + acc.byteOffset;
        e.count = acc.count;
    } catch (const std::runtime_error &err) {
        throw GlbError("accessor " + std::to_string(index) + ": " + err.what());
    }
    return e;
}

// Component `c` of the element at `p`, which need not be aligned.
template <typename T> T component(const uint8_t *p, int c) {
    T v;
    std::memcpy(&v, p + size_t(c) * sizeof(T), sizeof(T));
    return v;
}

template <typename T, typename Convert>
void copy_floats(const Elements &e, int comps, std::vector<float> &out, Convert convert) {
    const int have = std::min(e.comps, comps);
    for (size_t i = 0; i < e.count; ++i)
        for (int c = 0; c < have; ++c)
            out[i * comps + c] = convert(component<T>(e.data + i * e.stride, c));
}

template <typename T> void copy_indices(const Elements &e, std::vector<uint32_t> &out) {
    for (size_t i = 0; i < e.count; ++i)
        out[i] = component<T>(e.data + i * e.stride, 0);
}

} // namespace

std::vector<float> read_floats(const tinygltf::Model &model, int accessor_index, int comps) {
    const Elements e = accessor_elements(model, accessor_index);
    if (!e.count)
        return {};
    const auto &acc = model.accessors[accessor_index];
    if (acc.componentType == TINYGLTF_COMPONENT_TYPE_FLOAT && e.comps == comps &&
        e.stride == size_t(comps) * sizeof(float) && reinterpret_cast<uintptr_t>(e.data) % alignof(float) == 0) {
        const auto *from = reinterpret_cast<const float *>(e.data);
        return {from, from + e.count * size_t(comps)};
    }
    std::vector<float> out(e.count * comps, 1.0f);
    const bool unit = acc.normalized || comps == 4;
    switch (acc.componentType) {
    case TINYGLTF_COMPONENT_TYPE_FLOAT:
        if (e.comps == comps && e.stride == size_t(comps) * sizeof(float))
            std::memcpy(out.data(), e.data, out.size() * sizeof(float));
        else
            copy_floats<float>(e, comps, out, [](float v) { return v; });
        break;
    case TINYGLTF_COMPONENT_TYPE_UNSIGNED_BYTE:
        copy_floats<uint8_t>(e, comps, out, [d = unit ? 255.0f : 1.0f](uint8_t v) { return v / d; });
        break;
    case TINYGLTF_COMPONENT_TYPE_UNSIGNED_SHORT:
        copy_floats<uint16_t>(e, comps, out, [d = unit ? 65535.0f : 1.0f](uint16_t v) { return v / d; });
        break;
    case TINYGLTF_COMPONENT_TYPE_BYTE:
        copy_floats<int8_t>(e, comps, out, [n = acc.normalized](int8_t v) {
            return n ? std::max(float(v) / 127.0f, -1.0f) : float(v);
        });
        break;
    case TINYGLTF_COMPONENT_TYPE_SHORT:
        copy_floats<int16_t>(e, comps, out, [n = acc.normalized](int16_t v) {
            return n ? std::max(float(v) / 32767.0f, -1.0f) : float(v);
        });
        break;
    default:
        throw GlbError("accessor " + std::to_string(accessor_index) + ": unsupported component type " +
                       std::to_string(acc.componentType));
    }
    return out;
}

std::vector<uint32_t> read_indices(const tinygltf::Model &model, int accessor_index) {
    const Elements e = accessor_elements(model, accessor_index);
    std::vector<uint32_t> out(e.count);
    if (!e.count)
        return out;
    const auto &acc = model.accessors[accessor_index];
    if (acc.type != TINYGLTF_TYPE_SCALAR)
        throw GlbError("accessor " + std::to_string(accessor_index) + ": it holds indices but is not SCALAR");
    switch (acc.componentType) {
    case TINYGLTF_COMPONENT_TYPE_UNSIGNED_BYTE:
        copy_indices<uint8_t>(e, out);
        break;
    case TINYGLTF_COMPONENT_TYPE_UNSIGNED_SHORT:
        copy_indices<uint16_t>(e, out);
        break;
    case TINYGLTF_COMPONENT_TYPE_UNSIGNED_INT:
    case TINYGLTF_COMPONENT_TYPE_INT: // not a type glTF allows, but the same bits: a negative one is out of range
        if (e.stride == sizeof(uint32_t))
            std::memcpy(out.data(), e.data, out.size() * sizeof(uint32_t));
        else
            copy_indices<uint32_t>(e, out);
        break;
    default:
        throw GlbError("accessor " + std::to_string(accessor_index) + ": component type " +
                       std::to_string(acc.componentType) + " is not one of indices (5121, 5123, 5125)");
    }
    return out;
}

bool read_draco(const tinygltf::Model &model, const tinygltf::Primitive &prim, std::vector<float> &positions,
                std::vector<float> &normals, std::vector<float> &colors, std::vector<uint32_t> &indices) {
    const auto ext = prim.extensions.find("KHR_draco_mesh_compression");
    if (ext == prim.extensions.end())
        return false;
#ifdef ADACPP_RENDER_DRACO
    const tinygltf::Value &view_index = ext->second.Get("bufferView"), &ids = ext->second.Get("attributes");
    if (!view_index.IsInt() || !ids.IsObject())
        throw GlbError("malformed KHR_draco_mesh_compression");
    const auto [bytes, size] = view_bytes(model, view_index.Get<int>());
    draco::DecoderBuffer in;
    in.Init(reinterpret_cast<const char *>(bytes), size);
    draco::Decoder decoder;
    auto decoded = decoder.DecodeMeshFromBuffer(&in);
    if (!decoded.ok())
        throw GlbError("Draco decode failed: " + decoded.status().error_msg_string());
    const std::unique_ptr<draco::Mesh> mesh = std::move(decoded).value();
    const size_t points = mesh->num_points();

    // `comps` floats per point, as read_floats gives them: a missing component is 1, colours are 0..1.
    auto attribute = [&](const char *name, int comps, bool color, std::vector<float> &out) {
        if (!ids.Has(name) || !ids.Get(name).IsInt())
            return;
        const draco::PointAttribute *att = mesh->GetAttributeByUniqueId(uint32_t(ids.Get(name).Get<int>()));
        if (!att)
            throw GlbError(std::string("Draco data has no ") + name);
        const int have = std::min<int>(att->num_components(), comps);
        float scale = 1.0f;
        if (color && !att->normalized()) {
            if (att->data_type() == draco::DT_UINT8)
                scale = 1.0f / 255.0f;
            else if (att->data_type() == draco::DT_UINT16)
                scale = 1.0f / 65535.0f;
        }
        out.assign(points * comps, 1.0f);
        float v[4];
        for (draco::PointIndex i(0); i < points; ++i) {
            if (!att->ConvertValue<float>(att->mapped_index(i), int8_t(have), v))
                throw GlbError(std::string("Draco ") + name + " cannot be read");
            for (int c = 0; c < have; ++c)
                out[size_t(i.value()) * comps + c] = v[c] * scale;
        }
    };
    attribute("POSITION", 3, false, positions);
    attribute("NORMAL", 3, false, normals);
    attribute("COLOR_0", 4, true, colors);
    if (positions.empty())
        throw GlbError("Draco data has no POSITION");
    indices.resize(size_t(mesh->num_faces()) * 3);
    for (draco::FaceIndex f(0); f < mesh->num_faces(); ++f)
        for (int c = 0; c < 3; ++c)
            indices[size_t(f.value()) * 3 + c] = mesh->face(f)[c].value();
    return true;
#else
    (void) positions, (void) normals, (void) colors, (void) indices;
    // The uncompressed copy a GLB may carry beside the Draco data is read like any primitive.
    const auto pos = prim.attributes.find("POSITION");
    if (pos != prim.attributes.end() && accessor_at(model, pos->second).bufferView >= 0)
        return false;
    throw GlbError("KHR_draco_mesh_compression is not supported by this build");
#endif
}

namespace {

// How deep the JSON may nest. tinygltf turns extras and extensions into its own values by recursion, and so does
// nlohmann json write a document: in the browser, on a stack of 64 kB, that ends between 300 and 400 levels.
constexpr int kJsonMaxDepth = 200;

// Where the members of the document are that are looked at before tinygltf parses it (empty when absent).
struct JsonOutline {
    JsonSpan scene, scenes, extensions, extensions_used, images, buffer_views, buffers;
};

// The one pass over the JSON chunk before the parser's: finds those members, and throws for text that nests too deep.
// Nothing for bytes that are not a GLB with a JSON chunk inside them, and text that is no JSON is only gone through as
// far as it makes sense: tinygltf says what is wrong with those.
JsonOutline json_outline(const unsigned char *glb, size_t size) {
    JsonOutline found;
    auto u32 = [&](size_t at) {
        uint32_t v;
        std::memcpy(&v, glb + at, 4);
        return v;
    };
    if (!glb || size < 20 || u32(0) != 0x46546C67u || u32(16) != 0x4E4F534Au || u32(12) > size - 20)
        return found;
    const std::pair<std::string_view, JsonSpan *> members[] = {
        {"scene", &found.scene},           {"scenes", &found.scenes},
        {"extensions", &found.extensions}, {"extensionsUsed", &found.extensions_used},
        {"images", &found.images},         {"bufferViews", &found.buffer_views},
        {"buffers", &found.buffers},
    };
    const char *p = reinterpret_cast<const char *>(glb) + 20, *const end = p + u32(12);
    JsonSpan *open = nullptr; // the member whose value the scan is in
    const char *value = nullptr;
    // A value ends before the next key, or the brace that closes the document.
    auto close = [&](const char *at) {
        while (at > value && (at[-1] == ',' || at[-1] == ' ' || at[-1] == '\t' || at[-1] == '\n' || at[-1] == '\r'))
            --at;
        if (open)
            *open = {value, at};
        open = nullptr;
    };
    int depth = 0;
    while (p < end) {
        if (*p == '"') {
            const char *after = json_skip_string(p, end);
            if (!after)
                break;
            if (depth == 1)
                if (const char *at = json_skip_space(after, end); at < end && *at == ':') {
                    close(p);
                    const std::string_view key(p + 1, size_t(after - p - 2));
                    for (const auto &[name, member] : members)
                        if (key == name)
                            open = member;
                    value = json_skip_space(at + 1, end);
                }
            p = after;
            continue;
        }
        if (*p == '{' || *p == '[') {
            if (++depth > kJsonMaxDepth)
                throw GlbError("the JSON chunk nests deeper than " + std::to_string(kJsonMaxDepth) + " levels");
        } else if ((*p == '}' || *p == ']') && --depth == 0) {
            close(p);
            break;
        }
        ++p;
    }
    return found;
}

// The extras of the default scene.
JsonSpan scene_extras(const JsonOutline &doc) {
    size_t scene = 0;
    if (doc.scene)
        scene = size_t(std::max(0L, std::strtol(std::string(doc.scene.begin, doc.scene.end).c_str(), nullptr, 10)));
    return json_member(json_element(doc.scenes, scene), "extras");
}

// The readers of the object tables. Each takes what is at `p` and gives the position after it, or null for anything
// that is not just what adapy writes there: then the parser reads the table, and says what is wrong with it.
const char *read_string(const char *p, const char *end, std::string &out) {
    if (p >= end || *p != '"')
        return nullptr;
    const char *q = p + 1;
    while (q < end && *q >= 0x20 && *q < 0x7F && *q != '"' && *q != '\\')
        ++q;
    if (q < end && *q == '"') {
        out.assign(p + 1, q);
        return q + 1;
    }
    // Escapes, and text that has to be checked for being UTF-8.
    q = json_skip_string(p, end);
    if (!q)
        return nullptr;
    const auto text = nlohmann::json::parse(p, q, nullptr, false);
    if (!text.is_string())
        return nullptr;
    out = text.get<std::string>();
    return q;
}

const char *read_count(const char *p, const char *end, uint32_t &out) {
    const char *q = p;
    uint64_t v = 0;
    while (q < end && *q >= '0' && *q <= '9' && q - p < 10)
        v = v * 10 + uint64_t(*q++ - '0');
    if (q == p || (*p == '0' && q - p > 1) || v > UINT32_MAX)
        return nullptr;
    out = uint32_t(v);
    return q;
}

// {key: [first, second], ...}, not empty and each key once. `first` and `second` read an element of row `row`.
template <typename Row, typename First, typename Second>
bool read_table(JsonSpan table, std::vector<Row> &rows, First first, Second second) {
    const char *p = table.begin, *const end = table.end;
    const auto next = [&](char c) {
        p = json_skip_space(p, end);
        return p < end && *p == c ? (p = json_skip_space(p + 1, end), true) : false;
    };
    const auto read = [&](const char *behind) { // what a reader returns: where it stopped, null if it could not read
        p = behind;
        return p != nullptr;
    };
    if (!next('{'))
        return false;
    do {
        Row row{};
        if (!read(read_string(p, end, row.id)) || !next(':') || !next('[') || !read(first(p, end, row)) || !next(',') ||
            !read(second(p, end, row)) || !next(']'))
            return false;
        rows.push_back(std::move(row));
    } while (next(','));
    if (!next('}') || p != end)
        return false;
    std::unordered_set<std::string_view> ids;
    ids.reserve(rows.size());
    return std::all_of(rows.begin(), rows.end(), [&](const Row &r) { return ids.insert(r.id).second; });
}

// A copy of the GLB without the object tables of its default scene, which it puts into `tables`. Empty, and `tables`
// too, where there are none, or where they are too small a part of the GLB to be worth the copy.
std::vector<unsigned char> take_tables(const unsigned char *glb, size_t size, const JsonOutline &doc,
                                       ObjectTables &tables) {
    const JsonSpan extras = scene_extras(doc);
    if (!extras || *extras.begin != '{')
        return {};
    constexpr std::string_view kRanges = "draw_ranges_";
    // A name or an id, which may be a number.
    const auto text = [](const char *p, const char *end, std::string &out) {
        uint32_t number;
        const char *after = read_count(p, end, number);
        if (!after)
            return read_string(p, end, out);
        out = std::to_string(number);
        return number <= INT32_MAX ? after : nullptr;
    };
    std::vector<JsonSpan> taken;
    size_t length = 0;
    std::set<std::string> keys;
    const char *p = extras.begin + 1, *const end = extras.end;
    while (true) {
        std::string key;
        p = read_string(json_skip_space(p, end), end, key);
        if (!p || !keys.insert(key).second) // of equal keys the last one counts
            break;
        p = json_skip_space(p, end);
        if (p >= end || *p != ':')
            break;
        const char *value = json_skip_space(p + 1, end);
        p = json_skip_value(value, end);
        if (!p)
            break;
        const JsonSpan table{value, p};
        bool read = false;
        if (key == "id_hierarchy") {
            read = read_table(
                table, tables.hierarchy,
                [&](const char *at, const char *to, NamedObject &o) { return text(at, to, o.name); },
                [&](const char *at, const char *to, NamedObject &o) { return text(at, to, o.parent); });
            if (!read)
                tables.hierarchy.clear();
        } else if (key.starts_with(kRanges)) {
            std::vector<DrawRange> rows;
            read = read_table(
                table, rows, [](const char *at, const char *to, DrawRange &r) { return read_count(at, to, r.start); },
                [](const char *at, const char *to, DrawRange &r) { return read_count(at, to, r.count); });
            if (read)
                tables.ranges.emplace(key, std::move(rows));
        }
        if (read) {
            taken.push_back(table);
            length += size_t(table.end - table.begin);
        }
        p = json_skip_space(p, end);
        if (p < end && *p == '}') { // the end of the extras: all is read
            const auto u32 = [&](size_t at) {
                uint32_t v;
                std::memcpy(&v, glb + at, 4);
                return v;
            };
            const uint32_t total = u32(8), json = u32(12);
            // A header that is wrong is for the parser to refuse.
            if (taken.empty() || length < size / 64 || total > size || json % 4 || total < 20 + uint64_t(json))
                break;
            std::vector<unsigned char> out;
            out.reserve(size - length + taken.size() * 4 + 4);
            out.assign(glb, glb + 20);
            const auto *from = reinterpret_cast<const char *>(glb) + 20, *const text_end = from + json;
            for (const JsonSpan &t : taken) {
                constexpr std::string_view kTaken = "true";
                out.insert(out.end(), from, t.begin);
                out.insert(out.end(), kTaken.begin(), kTaken.end());
                from = t.end;
            }
            out.insert(out.end(), from, text_end);
            out.resize((out.size() + 3) & ~size_t(3), ' ');
            const auto now = uint32_t(out.size() - 20), whole = total - (json - now);
            std::memcpy(&out[8], &whole, 4);
            std::memcpy(&out[12], &now, 4);
            out.insert(out.end(), glb + 20 + json, glb + total);
            return out;
        }
        if (p >= end || *p != ',')
            break;
        ++p;
    }
    tables = {};
    return {};
}

// GlbLoadResult::extras and ::ada_ext_data, as the GLB holds them.
void read_passthrough(const JsonOutline &doc, GlbLoadResult &res) {
    if (const JsonSpan e = scene_extras(doc))
        res.extras.assign(e.begin, e.end);
    if (const JsonSpan e = json_member(doc.extensions, "ADA_EXT_data"))
        res.ada_ext_data.assign(e.begin, e.end);
}

// Whether the document uses EXT_/KHR_meshopt_compression, which tinygltf cannot read (decode_meshopt_glb).
bool uses_meshopt(const JsonOutline &doc) {
    return doc.extensions_used &&
           std::string_view(doc.extensions_used.begin, size_t(doc.extensions_used.end - doc.extensions_used.begin))
                   .find("meshopt_compression") != std::string_view::npos;
}

// An image in a bufferView: tinygltf points at its bytes without comparing the view with its buffer, although nothing
// here reads them.
void check_images(const JsonOutline &doc) {
    if (!doc.images || !doc.buffer_views || !doc.buffers)
        return;
    const auto images = nlohmann::json::parse(doc.images.begin, doc.images.end);
    if (std::none_of(images.begin(), images.end(),
                     [](const auto &i) { return i.is_object() && i.contains("bufferView"); }))
        return;
    const auto views = nlohmann::json::parse(doc.buffer_views.begin, doc.buffer_views.end);
    const auto buffers = nlohmann::json::parse(doc.buffers.begin, doc.buffers.end);
    for (size_t i = 0; i < images.size(); ++i) {
        if (!images[i].is_object() || !images[i].contains("bufferView"))
            continue;
        try {
            const auto &view =
                gdiff::glb_at(views, int64_t(gdiff::glb_uint(images[i], "bufferView", "image", true)), "bufferView");
            const auto &buffer =
                gdiff::glb_at(buffers, int64_t(gdiff::glb_uint(view, "buffer", "bufferView", true)), "buffer");
            const uint64_t length = gdiff::glb_uint(view, "byteLength", "bufferView", true);
            gdiff::check_view(gdiff::glb_uint(view, "byteOffset", "bufferView", false), std::max<uint64_t>(length, 1),
                              gdiff::glb_uint(buffer, "byteLength", "buffer", true), "buffer", "buffer");
        } catch (const std::runtime_error &e) {
            throw GlbError("image " + std::to_string(i) + ": " + e.what());
        }
    }
}

// EXT_meshopt_compression / KHR_meshopt_compression (what adapy's GLB writer emits with compression on):
// the compressed bytes sit in the BIN chunk, each compressed bufferView names a "fallback" buffer with no
// data that it decodes into. tinygltf knows neither, so the GLB is rewritten before parsing: every view is
// decoded into a region appended to BIN, pointed at it, and the fallback buffers dropped. A GLB without
// the extension comes back unchanged. `glb` is one json_outline() found a document in.
std::vector<unsigned char> decode_meshopt_glb(std::vector<unsigned char> glb) {
    auto u32 = [&](size_t at) {
        uint32_t v;
        std::memcpy(&v, glb.data() + at, 4);
        return v;
    };
    const uint32_t json_len = u32(12);
    // Parse as chars: an unsigned-char range needs std::char_traits<unsigned char>, which libc++ 19 dropped.
    const char *json_begin = reinterpret_cast<const char *>(glb.data()) + 20;
    nlohmann::json doc = nlohmann::json::parse(json_begin, json_begin + json_len);
    const char *ext_name = nullptr;
    for (const char *name : {"EXT_meshopt_compression", "KHR_meshopt_compression"})
        for (const auto &e : doc.value("extensionsUsed", nlohmann::json::array()))
            if (e == name)
                ext_name = name;
    if (!ext_name)
        return glb;

    std::vector<unsigned char> bin;
    const size_t bin_at = 20 + size_t((json_len + 3) & ~3u);
    if (bin_at + 8 <= glb.size() && u32(bin_at + 4) == 0x004E4942u) { // "BIN\0"
        const uint32_t bin_len = u32(bin_at);
        if (bin_len > glb.size() - bin_at - 8)
            throw GlbError("the BIN chunk (" + std::to_string(bin_len) + " bytes) runs past the end of the data");
        bin.assign(glb.begin() + bin_at + 8, glb.begin() + bin_at + 8 + bin_len);
    }
    glb.clear();
    glb.shrink_to_fit();

    // What every compressed view decodes into, checked before memory is taken for any: `extent` is how much of each
    // buffer they fill. A buffer's own byteLength is not trusted with an allocation.
    auto &buffers = doc["buffers"];
    auto &views = doc["bufferViews"];
    std::vector<gdiff::MeshoptView> packed(views.size());
    std::vector<uint64_t> extent(buffers.size(), 0);
    std::vector<char> fallback(buffers.size(), 0);
    for (size_t b = 0; b < buffers.size(); ++b) {
        const auto ext = buffers[b].value("extensions", nlohmann::json::object());
        fallback[b] = ext.contains(ext_name) && ext[ext_name].value("fallback", false);
    }
    auto compressed = [&](const nlohmann::json &view) {
        return view.contains("extensions") && view["extensions"].contains(ext_name);
    };
    for (size_t v = 0; v < views.size(); ++v) {
        try {
            const uint64_t b = gdiff::glb_uint(views[v], "buffer", "bufferView", false);
            if (b >= buffers.size())
                throw GlbError("it is in buffer " + std::to_string(b) + ", of " + std::to_string(buffers.size()));
            if (!compressed(views[v]))
                continue;
            if (!fallback[b])
                throw GlbError("it is compressed, but buffer " + std::to_string(b) + " is not a fallback buffer");
            packed[v] = gdiff::meshopt_view(views[v]["extensions"][ext_name], bin.size());
            const uint64_t at = gdiff::glb_uint(views[v], "byteOffset", "bufferView", false);
            gdiff::check_view(at, packed[v].decoded, gdiff::glb_uint(buffers[b], "byteLength", "buffer", true),
                              "buffer", "buffer");
            extent[b] = std::max(extent[b], at + packed[v].decoded);
        } catch (const std::runtime_error &e) {
            throw GlbError("bufferView " + std::to_string(v) + ": " + e.what());
        }
    }

    // Where each fallback buffer lands in the new BIN.
    std::vector<uint64_t> base(buffers.size(), 0);
    std::vector<int> remap(buffers.size(), 0);
    int kept = 0;
    uint64_t out_len = (uint64_t(bin.size()) + 15) & ~uint64_t(15);
    for (size_t b = 0; b < buffers.size(); ++b) {
        if (!fallback[b]) {
            remap[b] = kept++;
            continue;
        }
        base[b] = out_len;
        if (extent[b] > 0xFFFFFFF0u || out_len > 0xFFFFFFF0u - extent[b])
            throw GlbError("decoded GLB exceeds 4 GB");
        out_len = (out_len + extent[b] + 15) & ~uint64_t(15);
    }
    bin.resize(size_t(out_len), 0);

    for (size_t v = 0; v < views.size(); ++v) {
        auto &bv = views[v];
        const size_t b = size_t(gdiff::glb_uint(bv, "buffer", "bufferView", false));
        const uint64_t at = gdiff::glb_uint(bv, "byteOffset", "bufferView", false);
        if (compressed(bv)) {
            const gdiff::MeshoptView &mx = packed[v];
            const size_t count = size_t(mx.count), stride = size_t(mx.stride);
            unsigned char *dst = bin.data() + base[b] + at;
            // The index decoder writes numbers of up to 4 bytes and the filters of 8: where the view is not aligned
            // for them it decodes beside its place.
            const size_t align = mx.filter == gdiff::MeshoptFilter::None ? 4 : 8;
            std::vector<unsigned char> aside(at % align ? size_t(mx.decoded) : 0);
            unsigned char *to = aside.empty() ? dst : aside.data();
            const unsigned char *src = bin.data() + mx.offset;
            const size_t src_len = size_t(mx.length);
            const int rc = !mx.decoded    ? 0
                           : mx.mode == 0 ? meshopt_decodeVertexBuffer(to, count, stride, src, src_len)
                           : mx.mode == 1 ? meshopt_decodeIndexBuffer(to, count, stride, src, src_len)
                                          : meshopt_decodeIndexSequence(to, count, stride, src, src_len);
            if (rc != 0)
                throw GlbError("bufferView " + std::to_string(v) + ": meshopt decode failed (" +
                               gdiff::kMeshoptModes[mx.mode] + ")");
            switch (mx.filter) {
            case gdiff::MeshoptFilter::None:
                break;
            case gdiff::MeshoptFilter::Octahedral:
                meshopt_decodeFilterOct(to, count, stride);
                break;
            case gdiff::MeshoptFilter::Quaternion:
                meshopt_decodeFilterQuat(to, count, stride);
                break;
            case gdiff::MeshoptFilter::Exponential:
                meshopt_decodeFilterExp(to, count, stride);
                break;
            case gdiff::MeshoptFilter::Color:
                meshopt_decodeFilterColor(to, count, stride);
                break;
            }
            std::copy(aside.begin(), aside.end(), dst);
            bv["extensions"].erase(ext_name);
            if (bv["extensions"].empty())
                bv.erase("extensions");
        } else if (fallback[b]) {
            bv["byteLength"] = 0; // a buffer without data, and nothing decodes here: an accessor that reads it is told
        }
        if (fallback[b]) {
            bv["buffer"] = 0;
            bv["byteOffset"] = base[b] + at;
        } else {
            bv["buffer"] = remap[b];
        }
    }
    nlohmann::json kept_buffers = nlohmann::json::array();
    for (size_t b = 0; b < buffers.size(); ++b)
        if (!fallback[b])
            kept_buffers.push_back(buffers[b]);
    if (kept_buffers.empty())
        kept_buffers.push_back(nlohmann::json::object());
    kept_buffers[0]["byteLength"] = bin.size();
    doc["buffers"] = kept_buffers;
    for (const char *list : {"extensionsUsed", "extensionsRequired"}) {
        if (!doc.contains(list))
            continue;
        nlohmann::json rest = nlohmann::json::array();
        for (const auto &e : doc[list])
            if (e != ext_name)
                rest.push_back(e);
        doc[list] = rest;
    }

    std::string json = doc.dump();
    json.resize((json.size() + 3) & ~size_t(3), ' ');
    if (28 + uint64_t(json.size()) + bin.size() > UINT32_MAX)
        throw GlbError("decoded GLB exceeds 4 GB");
    std::vector<unsigned char> out;
    out.reserve(28 + json.size() + bin.size());
    auto put = [&](uint32_t v) {
        const auto *p = reinterpret_cast<const unsigned char *>(&v);
        out.insert(out.end(), p, p + 4);
    };
    put(0x46546C67u);
    put(2);
    put(uint32_t(28 + json.size() + bin.size()));
    put(uint32_t(json.size()));
    put(0x4E4F534Au);
    out.insert(out.end(), json.begin(), json.end());
    put(uint32_t(bin.size()));
    put(0x004E4942u);
    out.insert(out.end(), bin.begin(), bin.end());
    return out;
}

tinygltf::Model load_document(const unsigned char *bytes, size_t size, const JsonOutline &outline) {
    check_images(outline);
    tinygltf::TinyGLTF loader;
    tinygltf::Model model;
    std::string err, warn;
    // Images are never needed: the renderer does not texture.
    loader.SetImageLoader([](tinygltf::Image *, const int, std::string *, std::string *, int, int,
                             const unsigned char *, int, void *) { return true; },
                          nullptr);
    try {
        if (!loader.LoadBinaryFromMemory(&model, &err, &warn, bytes, unsigned(size)))
            throw GlbError(err);
    } catch (const std::out_of_range &) { // tinygltf takes the first byte of every buffer
        throw GlbError("a buffer has a byteLength of 0");
    }
#ifndef ADACPP_RENDER_DRACO
    for (const auto &ext : model.extensionsRequired)
        if (ext == "KHR_draco_mesh_compression")
            throw GlbError("it requires " + ext + ", not supported by this build");
#endif
    return model;
}

// The document in `bytes`, and what `res` wants of its text. `own` gives the bytes as a vector, to decode meshopt in.
template <typename Own>
tinygltf::Model parse(const unsigned char *bytes, size_t size, const std::string &name, GlbLoadResult *res,
                      ObjectTables *tables, Own own) {
    return with_glb_name(name, [&] {
        try {
            const JsonOutline outline = json_outline(bytes, size);
            if (res)
                read_passthrough(outline, *res);
            const auto load = [&](const unsigned char *glb, size_t length, const JsonOutline &doc) {
                if (tables)
                    if (const auto rest = take_tables(glb, length, doc, *tables); !rest.empty())
                        return load_document(rest.data(), rest.size(), json_outline(rest.data(), rest.size()));
                return load_document(glb, length, doc);
            };
            if (!uses_meshopt(outline))
                return load(bytes, size, outline);
            const std::vector<unsigned char> glb = decode_meshopt_glb(own());
            return load(glb.data(), glb.size(), json_outline(glb.data(), glb.size()));
        } catch (const GlbError &) {
            throw;
        } catch (const std::exception &e) { // what the parsers throw for a document they cannot take
            throw GlbError(e.what());
        }
    });
}

} // namespace

tinygltf::Model parse_glb_span(const unsigned char *bytes, size_t size, const std::string &name, GlbLoadResult *res,
                               ObjectTables *tables) {
    return parse(bytes, size, name, res, tables, [&] { return std::vector<unsigned char>(bytes, bytes + size); });
}

tinygltf::Model parse_glb(std::vector<unsigned char> bytes, const std::string &name, GlbLoadResult *res,
                          ObjectTables *tables) {
    return parse(bytes.data(), bytes.size(), name, res, tables, [&] { return std::move(bytes); });
}

} // namespace adacpp::render::detail
