#include "ngeom_meshopt.h"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <stdexcept>
#include <string>
#include <unordered_map>

#include "meshoptimizer.h"

namespace ngeom {

namespace {

void validate_indices_in_bounds(const uint32_t *indices, size_t count, size_t vertex_count, const char *context) {
    if (count == 0)
        return;
    uint32_t max_idx = 0;
    for (size_t i = 0; i < count; ++i)
        max_idx = std::max(max_idx, indices[i]);
    if (static_cast<size_t>(max_idx) >= vertex_count) {
        for (size_t i = 0; i < count; ++i) {
            if (static_cast<size_t>(indices[i]) >= vertex_count)
                throw std::invalid_argument(std::string(context) + ": index " + std::to_string(indices[i]) +
                                            " at position " + std::to_string(i) + " >= vertex_count " +
                                            std::to_string(vertex_count));
        }
    }
}

} // namespace

SimplifiedMesh meshopt_simplify_mesh(const std::vector<float> &positions, const std::vector<uint32_t> &indices,
                                     float threshold, float target_error) {
    if (positions.size() % 3 != 0)
        throw std::invalid_argument("meshopt_simplify_mesh: positions size " + std::to_string(positions.size()) +
                                    " is not a multiple of 3");
    if (indices.size() % 3 != 0)
        throw std::invalid_argument("meshopt_simplify_mesh: indices size " + std::to_string(indices.size()) +
                                    " is not a multiple of 3");
    if (!std::isfinite(threshold) || threshold < 0.0f || threshold > 1.0f)
        throw std::invalid_argument("meshopt_simplify_mesh: threshold must be finite in [0, 1]");
    if (!std::isfinite(target_error) || target_error < 0.0f)
        throw std::invalid_argument("meshopt_simplify_mesh: target_error must be finite and >= 0");

    const size_t index_count = indices.size();
    const size_t vertex_count = positions.size() / 3;
    validate_indices_in_bounds(indices.data(), index_count, vertex_count, "meshopt_simplify_mesh");

    SimplifiedMesh out;
    if (index_count < 3 || vertex_count < 3) {
        out.positions = positions;
        out.indices = indices;
        return out;
    }
    const size_t target =
        std::min<size_t>(index_count, static_cast<size_t>(static_cast<double>(index_count) * threshold));
    std::vector<uint32_t> dest(index_count);
    float result_error = 0.0f;
    const size_t new_count =
        meshopt_simplify(dest.data(), indices.data(), index_count, positions.data(), vertex_count, sizeof(float) * 3,
                         target, target_error, meshopt_SimplifyLockBorder, &result_error);

    // compact to surviving vertices, dropping degenerate triangles (simplify_meshopt)
    std::unordered_map<uint32_t, uint32_t> remap;
    remap.reserve(new_count);
    out.indices.reserve(new_count);
    for (size_t i = 0; i + 2 < new_count; i += 3) {
        const uint32_t a = dest[i], b = dest[i + 1], c = dest[i + 2];
        if (a == b || b == c || a == c)
            continue; // degenerate
        for (uint32_t idx : {a, b, c}) {
            auto it = remap.find(idx);
            uint32_t ni;
            if (it == remap.end()) {
                ni = static_cast<uint32_t>(out.positions.size() / 3);
                remap.emplace(idx, ni);
                const size_t base = static_cast<size_t>(idx) * 3;
                out.positions.insert(out.positions.end(), positions.data() + base, positions.data() + base + 3);
            } else {
                ni = it->second;
            }
            out.indices.push_back(ni);
        }
    }
    return out;
}

std::vector<unsigned char> meshopt_encode_vertices(const void *data, size_t count, size_t stride) {
    if (stride == 0 || stride > 256 || stride % 4 != 0)
        throw std::invalid_argument("meshopt_encode_vertices: stride " + std::to_string(stride) +
                                    " is not a multiple of 4 in 4..256");
    if (count > SIZE_MAX / 2 / stride)
        throw std::invalid_argument("meshopt_encode_vertices: count x stride overflows");
    if (count > 0 && !data)
        throw std::invalid_argument("meshopt_encode_vertices: null data with non-zero count");
    std::vector<unsigned char> buf(meshopt_encodeVertexBufferBound(count, stride));
    const size_t n = meshopt_encodeVertexBuffer(buf.data(), buf.size(), data, count, stride);
    if (n == 0)
        throw std::runtime_error("meshopt_encode_vertices: meshopt_encodeVertexBuffer failed");
    buf.resize(n);
    return buf;
}

std::vector<unsigned char> meshopt_encode_indices(const uint32_t *indices, size_t count, size_t vertex_count) {
    if (count > 0 && !indices)
        throw std::invalid_argument("meshopt_encode_indices: null indices with non-zero count");
    if (count > SIZE_MAX / 8)
        throw std::invalid_argument("meshopt_encode_indices: index count " + std::to_string(count) + " overflows");
    validate_indices_in_bounds(indices, count, vertex_count, "meshopt_encode_indices");
    std::vector<unsigned char> buf(meshopt_encodeIndexSequenceBound(count, vertex_count));
    const size_t n =
        meshopt_encodeIndexSequence(buf.data(), buf.size(), reinterpret_cast<const unsigned int *>(indices), count);
    if (n == 0)
        throw std::runtime_error("meshopt_encode_indices: meshopt_encodeIndexSequence failed");
    buf.resize(n);
    return buf;
}

// The decoders below return an empty vector for a decode failure AND for arguments meshoptimizer only
// asserts on (a stride that is not a multiple of 4 in 4..256, an index size that is not 2 or 4, a
// size that overflows): in a release build those asserts are gone and the decoder would write past
// its buffer.
std::vector<unsigned char> meshopt_decode_vertices(const unsigned char *enc, size_t enc_size, size_t count,
                                                   size_t stride) {
    if (stride == 0 || stride > 256 || stride % 4 != 0 || count > SIZE_MAX / 2 / stride)
        return {};
    std::vector<unsigned char> dest(count * stride);
    if (meshopt_decodeVertexBuffer(dest.data(), count, stride, enc, enc_size) != 0)
        dest.clear();
    return dest;
}

std::vector<unsigned char> meshopt_decode_indices(const unsigned char *enc, size_t enc_size, size_t count,
                                                  size_t index_size) {
    if ((index_size != 2 && index_size != 4) || count > SIZE_MAX / 2 / index_size)
        return {};
    std::vector<unsigned char> out(count * index_size);
    if (meshopt_decodeIndexSequence(out.data(), count, index_size, enc, enc_size) != 0)
        out.clear();
    return out;
}

} // namespace ngeom
