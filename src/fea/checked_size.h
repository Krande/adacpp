// Sizes made of numbers that a file or a caller gives, multiplied and added up without wrapping around.
#pragma once

#include <cstddef>
#include <cstdint>
#include <initializer_list>
#include <optional>

namespace adacpp::fea {

// The product of `factors`, none when it is more than `limit` (by default the bytes one array can have). A 0
// does not hide the other factors: {2^62, 4, 0} is refused too, as numpy refuses that shape, so the product
// of any of the factors fits as well.
inline std::optional<uint64_t> checked_product(std::initializer_list<uint64_t> factors, uint64_t limit = PTRDIFF_MAX) {
    uint64_t product = 1;
    bool zero = false;
    for (const uint64_t f : factors) {
        if (f == 0) {
            zero = true;
            continue;
        }
        if (product > limit / f)
            return std::nullopt;
        product *= f;
    }
    return zero ? 0 : product;
}

// Whether none of the `n` counts is negative and together they are exactly `total`.
inline bool adds_up_to(const int64_t *counts, std::size_t n, uint64_t total) {
    for (std::size_t i = 0; i < n; ++i) {
        if (counts[i] < 0 || static_cast<uint64_t>(counts[i]) > total)
            return false;
        total -= static_cast<uint64_t>(counts[i]);
    }
    return total == 0;
}

} // namespace adacpp::fea
