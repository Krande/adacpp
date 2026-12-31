#pragma once
// Names on stderr the solids of a STEP file that are left out as a record of them leads back to itself, for the
// conversions that give back a number and no reasons.

#include <cstdio>
#include <map>
#include <mutex>
#include <string>

#include "step_reader.h"

namespace adacpp::step {

class CircularSolids {
public:
    // After `r` resolved the solid `id`, on any thread and any number of times. True if it is left out.
    bool add(long id, const Resolver &r) {
        if (r.circular_solid().empty())
            return false;
        const std::lock_guard<std::mutex> lock(mutex_);
        solids_.emplace(id, r.circular_solid());
        return true;
    }
    bool has(long id) const {
        return solids_.count(id) > 0;
    }
    void report(const char *output, size_t total) {
        constexpr size_t MAX_NAMED = 20;
        std::string named;
        size_t n = 0;
        for (auto it = solids_.begin(); it != solids_.end() && n < MAX_NAMED; ++it, ++n)
            named += (n ? ", " : "") + it->second;
        if (n)
            std::fprintf(stderr, "[STEP-DROPPED] %zu of %zu solids refer to themselves and are NOT in %s: %s%s\n",
                         solids_.size(), total, output, named.c_str(), solids_.size() > n ? ", ..." : "");
        solids_.clear();
    }

private:
    std::mutex mutex_;
    std::map<long, std::string> solids_;
};

} // namespace adacpp::step
