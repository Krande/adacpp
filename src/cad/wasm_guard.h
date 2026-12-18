#pragma once
// Entry-point guard for the standalone wasm modules whose verbs report failure as a number (-1, or 0
// for the writers) and the reason on stderr. The code under them mostly follows that convention, but
// a throw (a malformed file, std::bad_alloc) would otherwise leave the verb as an exception the
// caller must know to catch; here it becomes the module's own error value, and the instance stays
// usable for the next call.
#include <cstdio>
#include <exception>

namespace adacpp {

template <typename F> long guard_failure_code(const char *verb, long failure, F &&body) {
    try {
        return body();
    } catch (const std::exception &e) {
        std::fprintf(stderr, "%s failed: %s\n", verb, e.what());
    } catch (...) {
        std::fprintf(stderr, "%s failed: unknown exception\n", verb);
    }
    return failure;
}

} // namespace adacpp
