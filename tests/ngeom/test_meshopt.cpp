// Standalone ASan/UBSan unit tests for ngeom::meshopt_simplify_mesh,
// ngeom::meshopt_encode_indices, and ngeom::meshopt_encode_vertices.
#include "ngeom_meshopt.h"

#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <limits>
#include <stdexcept>
#include <vector>

namespace {

int g_fail = 0;

void check(bool cond, const char *msg, int line) {
    if (!cond) {
        std::fprintf(stderr, "FAIL (line %d): %s\n", line, msg);
        ++g_fail;
    }
}

#define CHECK(cond, msg) check((cond), (msg), __LINE__)

template <class Fn> void expect_invalid_arg(Fn &&fn, const char *msg, int line) {
    try {
        fn();
        std::fprintf(stderr, "FAIL (line %d): expected std::invalid_argument for %s\n", line, msg);
        ++g_fail;
    } catch (const std::invalid_argument &) {
        // expected
    } catch (const std::exception &e) {
        std::fprintf(stderr, "FAIL (line %d): unexpected exception for %s: %s\n", line, msg, e.what());
        ++g_fail;
    }
}

#define EXPECT_INVALID_ARG(fn, msg) expect_invalid_arg((fn), (msg), __LINE__)

// Flat 4x4 grid on z = 0: 25 vertices, 32 triangles (interior coplanar tris collapse at target_error=0).
void make_flat_grid(std::vector<float> &pos, std::vector<uint32_t> &idx) {
    pos.clear();
    idx.clear();
    const uint32_t N = 5;
    for (uint32_t y = 0; y < N; ++y) {
        for (uint32_t x = 0; x < N; ++x) {
            pos.push_back(static_cast<float>(x));
            pos.push_back(static_cast<float>(y));
            pos.push_back(0.0f);
        }
    }
    for (uint32_t y = 0; y < N - 1; ++y) {
        for (uint32_t x = 0; x < N - 1; ++x) {
            uint32_t v0 = y * N + x;
            uint32_t v1 = v0 + 1;
            uint32_t v2 = v0 + N;
            uint32_t v3 = v2 + 1;
            idx.push_back(v0);
            idx.push_back(v1);
            idx.push_back(v3);
            idx.push_back(v0);
            idx.push_back(v3);
            idx.push_back(v2);
        }
    }
}

void test_simplify_valid_and_empty() {
    // Empty input returns empty output.
    {
        auto r = ngeom::meshopt_simplify_mesh({}, {}, 0.5f, 0.0f);
        CHECK(r.positions.empty() && r.indices.empty(), "empty mesh stays empty");
    }
    // Small valid input (< 3 vertices, 0 indices) returns unchanged.
    {
        std::vector<float> p = {0, 0, 0, 1, 0, 0};
        auto r = ngeom::meshopt_simplify_mesh(p, {}, 0.5f, 0.0f);
        CHECK(r.positions == p && r.indices.empty(), "2 vertices with 0 indices returned unchanged");
    }
    // Valid coplanar grid simplifies and produces valid compacted output.
    {
        std::vector<float> pos;
        std::vector<uint32_t> idx;
        make_flat_grid(pos, idx);
        auto r = ngeom::meshopt_simplify_mesh(pos, idx, 0.5f, 1e-2f);
        CHECK(r.positions.size() % 3 == 0, "output positions divisible by 3");
        CHECK(r.indices.size() % 3 == 0, "output indices divisible by 3");
        CHECK(!r.indices.empty() && r.indices.size() < idx.size(), "coplanar grid simplified");
        const size_t nv = r.positions.size() / 3;
        CHECK(nv <= pos.size() / 3, "compacted vertex count does not grow");
        for (uint32_t v : r.indices) {
            CHECK(v < nv, "every output index is in bounds");
        }
    }
    // Boundary threshold values 0.0f and 1.0f with target_error=0.0f are valid.
    {
        std::vector<float> pos;
        std::vector<uint32_t> idx;
        make_flat_grid(pos, idx);
        auto r0 = ngeom::meshopt_simplify_mesh(pos, idx, 0.0f, 0.0f);
        CHECK(r0.indices.size() % 3 == 0 && !r0.indices.empty(), "threshold=0.0f valid");
        auto r1 = ngeom::meshopt_simplify_mesh(pos, idx, 1.0f, 0.0f);
        CHECK(r1.indices.size() == idx.size(), "threshold=1.0f keeps triangles");
    }
}

void test_simplify_invalid_inputs() {
    const std::vector<float> tri_pos = {0, 0, 0, 1, 0, 0, 0, 1, 0};
    const std::vector<uint32_t> tri_idx = {0, 1, 2};
    const float nan_f = std::numeric_limits<float>::quiet_NaN();
    const float inf_f = std::numeric_limits<float>::infinity();

    // positions.size() % 3 != 0 (including small sizes before early return)
    EXPECT_INVALID_ARG(([&] { (void) ngeom::meshopt_simplify_mesh({0, 1}, {}, 0.5f, 0.0f); }), "positions size 2");
    EXPECT_INVALID_ARG(
        ([&] { (void) ngeom::meshopt_simplify_mesh({0, 0, 0, 1, 0, 0, 0, 1, 0, 4}, tri_idx, 0.5f, 0.0f); }),
        "positions size 10");

    // indices.size() % 3 != 0 (including small sizes before early return)
    EXPECT_INVALID_ARG(([&] { (void) ngeom::meshopt_simplify_mesh(tri_pos, {0, 1}, 0.5f, 0.0f); }), "indices size 2");
    EXPECT_INVALID_ARG(([&] { (void) ngeom::meshopt_simplify_mesh(tri_pos, {0, 1, 2, 0}, 0.5f, 0.0f); }),
                       "indices size 4");

    // Out-of-bounds indices: vertex_count, 0x55555556 (overflows uint32_t idx * 3), UINT32_MAX, and with empty
    // positions
    EXPECT_INVALID_ARG(([&] { (void) ngeom::meshopt_simplify_mesh(tri_pos, {0, 1, 3}, 0.5f, 0.0f); }),
                       "index == vertex_count");
    EXPECT_INVALID_ARG(([&] { (void) ngeom::meshopt_simplify_mesh(tri_pos, {0, 1, 0x55555556u}, 0.5f, 0.0f); }),
                       "index 0x55555556 (uint32 mul overflow)");
    EXPECT_INVALID_ARG(([&] { (void) ngeom::meshopt_simplify_mesh(tri_pos, {0, 1, UINT32_MAX}, 0.5f, 0.0f); }),
                       "index UINT32_MAX");
    EXPECT_INVALID_ARG(([&] { (void) ngeom::meshopt_simplify_mesh({}, {0, 0, 0}, 0.5f, 0.0f); }),
                       "non-empty indices with 0 vertices");
    EXPECT_INVALID_ARG(([&] { (void) ngeom::meshopt_simplify_mesh({0, 0, 0, 1, 0, 0}, {0, 1, 2}, 0.5f, 0.0f); }),
                       "oob index with <3 vertices (before early return)");

    // Non-finite or out-of-range threshold
    EXPECT_INVALID_ARG(([&] { (void) ngeom::meshopt_simplify_mesh(tri_pos, tri_idx, nan_f, 0.0f); }), "threshold NaN");
    EXPECT_INVALID_ARG(([&] { (void) ngeom::meshopt_simplify_mesh(tri_pos, tri_idx, inf_f, 0.0f); }), "threshold +Inf");
    EXPECT_INVALID_ARG(([&] { (void) ngeom::meshopt_simplify_mesh(tri_pos, tri_idx, -inf_f, 0.0f); }),
                       "threshold -Inf");
    EXPECT_INVALID_ARG(([&] { (void) ngeom::meshopt_simplify_mesh(tri_pos, tri_idx, -0.01f, 0.0f); }),
                       "threshold negative");
    EXPECT_INVALID_ARG(([&] { (void) ngeom::meshopt_simplify_mesh(tri_pos, tri_idx, 1.01f, 0.0f); }), "threshold > 1");
    // Also validated before early return on empty mesh
    EXPECT_INVALID_ARG(([&] { (void) ngeom::meshopt_simplify_mesh({}, {}, nan_f, 0.0f); }),
                       "threshold NaN on empty mesh");

    // Non-finite or negative target_error
    EXPECT_INVALID_ARG(([&] { (void) ngeom::meshopt_simplify_mesh(tri_pos, tri_idx, 0.5f, nan_f); }),
                       "target_error NaN");
    EXPECT_INVALID_ARG(([&] { (void) ngeom::meshopt_simplify_mesh(tri_pos, tri_idx, 0.5f, inf_f); }),
                       "target_error +Inf");
    EXPECT_INVALID_ARG(([&] { (void) ngeom::meshopt_simplify_mesh(tri_pos, tri_idx, 0.5f, -inf_f); }),
                       "target_error -Inf");
    EXPECT_INVALID_ARG(([&] { (void) ngeom::meshopt_simplify_mesh(tri_pos, tri_idx, 0.5f, -1e-4f); }),
                       "target_error negative");
    EXPECT_INVALID_ARG(([&] { (void) ngeom::meshopt_simplify_mesh({}, {}, 0.5f, -1.0f); }),
                       "target_error negative on empty mesh");
}

void test_encode_indices() {
    // Valid round-trip
    const std::vector<uint32_t> idx = {0, 1, 2, 2, 1, 3};
    {
        auto enc = ngeom::meshopt_encode_indices(idx.data(), idx.size(), 4);
        CHECK(!enc.empty(), "valid encode_indices produces non-empty bytes");
        auto dec = ngeom::meshopt_decode_indices(enc.data(), enc.size(), idx.size(), 4);
        CHECK(dec.size() == idx.size() * 4 && std::memcmp(dec.data(), idx.data(), dec.size()) == 0,
              "encode/decode_indices round-trip matches");
    }
    // Empty count == 0 succeeds (even with nullptr) and decodes to empty.
    {
        auto enc = ngeom::meshopt_encode_indices(nullptr, 0, 0);
        CHECK(!enc.empty(), "empty encode_indices produces valid header+tail");
        auto dec = ngeom::meshopt_decode_indices(enc.data(), enc.size(), 0, 4);
        CHECK(dec.empty(), "empty encode_indices decodes to 0 bytes");
    }
    // Out-of-bounds index (vertex_count too small)
    EXPECT_INVALID_ARG(([&] { (void) ngeom::meshopt_encode_indices(idx.data(), idx.size(), 3); }),
                       "encode_indices index == vertex_count");
    EXPECT_INVALID_ARG(([&] { (void) ngeom::meshopt_encode_indices(idx.data(), idx.size(), 0); }),
                       "encode_indices vertex_count == 0");
    {
        const uint32_t big[] = {0, UINT32_MAX, 1};
        EXPECT_INVALID_ARG(([&] { (void) ngeom::meshopt_encode_indices(big, 3, 10); }), "encode_indices UINT32_MAX");
    }
    // Null pointer with count > 0
    EXPECT_INVALID_ARG(([&] { (void) ngeom::meshopt_encode_indices(nullptr, 3, 10); }),
                       "encode_indices nullptr with count > 0");
    // Overflowing count
    EXPECT_INVALID_ARG(([&] { (void) ngeom::meshopt_encode_indices(idx.data(), SIZE_MAX / 8 + 1, 10); }),
                       "encode_indices count > SIZE_MAX / 8");
}

void test_encode_vertices() {
    const std::vector<float> verts = {0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11};
    // Valid round-trip
    {
        auto enc = ngeom::meshopt_encode_vertices(verts.data(), 4, 12);
        CHECK(!enc.empty(), "valid encode_vertices produces non-empty bytes");
        auto dec = ngeom::meshopt_decode_vertices(enc.data(), enc.size(), 4, 12);
        CHECK(dec.size() == 4 * 12 && std::memcmp(dec.data(), verts.data(), dec.size()) == 0,
              "encode/decode_vertices round-trip matches");
    }
    // Empty count == 0 succeeds (even with nullptr) and decodes to empty.
    {
        auto enc = ngeom::meshopt_encode_vertices(nullptr, 0, 12);
        CHECK(!enc.empty(), "empty encode_vertices produces valid header+tail");
        auto dec = ngeom::meshopt_decode_vertices(enc.data(), enc.size(), 0, 12);
        CHECK(dec.empty(), "empty encode_vertices decodes to 0 bytes");
    }
    // Invalid strides
    for (size_t bad_stride : {size_t(0), size_t(1), size_t(3), size_t(10), size_t(260)}) {
        EXPECT_INVALID_ARG(([&] { (void) ngeom::meshopt_encode_vertices(verts.data(), 1, bad_stride); }),
                           "encode_vertices invalid stride");
    }
    // Null pointer with count > 0
    EXPECT_INVALID_ARG(([&] { (void) ngeom::meshopt_encode_vertices(nullptr, 1, 12); }),
                       "encode_vertices nullptr with count > 0");
    // Overflowing count
    EXPECT_INVALID_ARG(([&] { (void) ngeom::meshopt_encode_vertices(verts.data(), SIZE_MAX / 2 / 12 + 1, 12); }),
                       "encode_vertices count overflow");
}

} // namespace

int main() {
    test_simplify_valid_and_empty();
    test_simplify_invalid_inputs();
    test_encode_indices();
    test_encode_vertices();
    if (g_fail) {
        std::fprintf(stderr, "test_meshopt: %d failures\n", g_fail);
        return 1;
    }
    std::printf("test_meshopt: PASS\n");
    return 0;
}
