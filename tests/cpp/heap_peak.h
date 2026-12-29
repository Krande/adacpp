// How much a program has on the heap at most, counted at operator new: every std::vector, not what a driver or a C
// library takes for itself. To be included by one source file of a program: it replaces the global operators.
#pragma once

#include <atomic>
#include <cstddef>
#include <cstdlib>
#include <new>

namespace heap_peak {

inline std::atomic<size_t> now{0}, most{0};

// From here on: `most` is what there is now, until there is more.
inline void restart() {
    most = now.load();
}

constexpr size_t kHeader = alignof(std::max_align_t) > sizeof(size_t) ? alignof(std::max_align_t) : sizeof(size_t);

inline void *take(size_t bytes) {
    void *at = std::malloc(bytes + kHeader);
    if (!at)
        throw std::bad_alloc();
    *static_cast<size_t *>(at) = bytes;
    const size_t all = now += bytes;
    for (size_t before = most; before < all && !most.compare_exchange_weak(before, all);) {}
    return static_cast<char *>(at) + kHeader;
}

inline void give(void *p) noexcept {
    if (!p)
        return;
    void *at = static_cast<char *>(p) - kHeader;
    now -= *static_cast<size_t *>(at);
    std::free(at);
}

} // namespace heap_peak

void *operator new(size_t bytes) {
    return heap_peak::take(bytes);
}
void *operator new[](size_t bytes) {
    return heap_peak::take(bytes);
}
void operator delete(void *p) noexcept {
    heap_peak::give(p);
}
void operator delete[](void *p) noexcept {
    heap_peak::give(p);
}
void operator delete(void *p, size_t) noexcept {
    heap_peak::give(p);
}
void operator delete[](void *p, size_t) noexcept {
    heap_peak::give(p);
}
