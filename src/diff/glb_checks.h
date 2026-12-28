#pragma once
// What every reader of a GLB checks before it uses a number the file gives: indices into its arrays, unsigned
// fields, byte ranges, and the parameters of a meshopt-compressed bufferView. Shared by the diff's reader
// (glb_reader.h) and the renderer's (src/render/glb_parse.cpp), so both refuse the same files. A failed check
// throws std::runtime_error saying which one. Needs nlohmann json only. Sizes are 64 bit, also in a wasm32 build.

#include <cstddef>
#include <cstdint>
#include <stdexcept>
#include <string>

#include <json.hpp>

namespace adacpp {
namespace gdiff {

using njson = nlohmann::json;

// arr[i] for a JSON array and an index taken from the file: throws instead of reading out of range.
inline const njson &glb_at(const njson &arr, int64_t i, const char *what) {
    if (!arr.is_array() || i < 0 || (uint64_t) i >= arr.size())
        throw std::runtime_error(std::string("malformed GLB: ") + what + " index " + std::to_string(i) +
                                 " is out of range");
    return arr[(size_t) i];
}

// A non-negative integer field of a JSON object (``dflt`` when absent and ``required`` is false).
inline uint64_t glb_uint(const njson &o, const char *key, const char *what, bool required, uint64_t dflt = 0) {
    auto it = o.find(key);
    if (it == o.end() || it->is_null()) {
        if (required)
            throw std::runtime_error(std::string("malformed GLB: ") + what + " has no '" + key + "'");
        return dflt;
    }
    if (!it->is_number_integer() || (!it->is_number_unsigned() && it->get<int64_t>() < 0))
        throw std::runtime_error(std::string("malformed GLB: ") + what + " '" + key +
                                 "' is not a non-negative integer");
    return it->get<uint64_t>();
}

// a*b without wrapping: false when it would overflow.
inline bool mul_ok(uint64_t a, uint64_t b, uint64_t &r) {
    if (a != 0 && b > UINT64_MAX / a)
        return false;
    r = a * b;
    return true;
}

// Bytes an accessor of ``count`` elements of ``elem`` bytes at ``stride`` spans, from its first byte.
inline uint64_t span_bytes(uint64_t count, uint64_t elem, uint64_t stride, const char *what) {
    if (count == 0)
        return 0;
    uint64_t gaps;
    if (!mul_ok(count - 1, stride, gaps) || gaps > UINT64_MAX - elem)
        throw std::runtime_error(std::string("malformed GLB: ") + what + " size overflows");
    return gaps + elem;
}

// A bufferView's bytes against the ``size`` bytes they are in: ``where``, ``name`` for short.
inline void check_view(uint64_t offset, uint64_t length, uint64_t size, const char *where, const char *name) {
    if (offset > size || length > size - offset)
        throw std::runtime_error(std::string("malformed GLB: bufferView runs past the end of the ") + where +
                                 " (offset " + std::to_string(offset) + ", length " + std::to_string(length) + ", " +
                                 name + " " + std::to_string(size) + " bytes)");
}

// An accessor's elements (``count`` of ``elem`` bytes, one every ``stride``) against the bytes of its bufferView.
inline void check_elements(uint64_t offset, uint64_t count, uint64_t elem, uint64_t stride, uint64_t view_length) {
    if (stride < elem)
        throw std::runtime_error("malformed GLB: bufferView byteStride is smaller than the element");
    if (offset > view_length || span_bytes(count, elem, stride, "accessor") > view_length - offset)
        throw std::runtime_error("malformed GLB: accessor runs past its bufferView");
}

enum class MeshoptFilter { None, Octahedral, Quaternion, Exponential, Color };
inline constexpr const char *kMeshoptModes[] = {"ATTRIBUTES", "TRIANGLES", "INDICES"};
inline constexpr const char *kMeshoptFilters[] = {"NONE", "OCTAHEDRAL", "QUATERNION", "EXPONENTIAL", "COLOR"};

// The EXT_/KHR_meshopt_compression object of a bufferView, checked: safe to hand to meshoptimizer's decoders, which
// only assert what they need of it, with room for ``decoded`` bytes.
struct MeshoptView {
    uint64_t offset = 0, length = 0; // the compressed bytes, inside the BIN chunk
    uint64_t count = 0, stride = 0;
    uint64_t decoded = 0;                       // count * stride
    int mode = 0;                               // into kMeshoptModes
    MeshoptFilter filter = MeshoptFilter::None; // names in kMeshoptFilters
};

inline MeshoptView meshopt_view(const njson &e, uint64_t bin_size) {
    if (!e.is_object())
        throw std::runtime_error("malformed GLB: meshopt extension is not an object");
    if (glb_uint(e, "buffer", "meshopt extension", false) != 0)
        throw std::runtime_error("unsupported GLB: only buffer 0 (the BIN chunk) is supported");
    MeshoptView v;
    v.offset = glb_uint(e, "byteOffset", "meshopt extension", false);
    v.length = glb_uint(e, "byteLength", "meshopt extension", true);
    v.count = glb_uint(e, "count", "meshopt extension", true);
    v.stride = glb_uint(e, "byteStride", "meshopt extension", true);
    if (v.offset > bin_size || v.length > bin_size - v.offset)
        throw std::runtime_error("malformed GLB: compressed bufferView runs past the end of the BIN chunk");
    // Which of ``names`` the member ``key`` holds; the first when it is absent.
    auto named = [&e](const char *key, auto &names) {
        const auto it = e.find(key);
        if (it == e.end())
            return 0;
        if (!it->is_string())
            throw std::runtime_error(std::string("malformed GLB: meshopt ") + key + " is not a string");
        const auto &name = it->template get_ref<const std::string &>();
        int i = 0;
        for (const char *known : names) {
            if (name == known)
                return i;
            ++i;
        }
        throw std::runtime_error(std::string("malformed GLB: unknown meshopt ") + key + " '" + name + "'");
    };
    v.mode = named("mode", kMeshoptModes);
    v.filter = MeshoptFilter(named("filter", kMeshoptFilters));
    if (v.mode == 0 ? (v.stride == 0 || v.stride > 256 || v.stride % 4 != 0) : (v.stride != 2 && v.stride != 4))
        throw std::runtime_error("malformed GLB: meshopt byteStride " + std::to_string(v.stride) +
                                 " is not valid for mode " + kMeshoptModes[v.mode]);
    if (v.mode == 1 && v.count % 3 != 0)
        throw std::runtime_error("malformed GLB: meshopt TRIANGLES count is not a multiple of 3");
    if (v.filter != MeshoptFilter::None) {
        const bool fits = v.filter == MeshoptFilter::Exponential  ? true
                          : v.filter == MeshoptFilter::Quaternion ? v.stride == 8
                                                                  : v.stride == 4 || v.stride == 8;
        if (v.mode != 0 || !fits)
            throw std::runtime_error(std::string("malformed GLB: meshopt filter '") + kMeshoptFilters[int(v.filter)] +
                                     "' is not valid for mode " + kMeshoptModes[v.mode] + " and byteStride " +
                                     std::to_string(v.stride));
    }
    // The most a compressed byte can stand for: one control byte for 256 vertices' next 4 bytes. More than that cannot
    // decode, and is refused before memory is taken for it.
    if (!mul_ok(v.count, v.stride, v.decoded) || v.decoded / 1024 > v.length)
        throw std::runtime_error("malformed GLB: meshopt count " + std::to_string(v.count) + " is more than its " +
                                 std::to_string(v.length) + " compressed bytes can hold");
    return v;
}

} // namespace gdiff
} // namespace adacpp
