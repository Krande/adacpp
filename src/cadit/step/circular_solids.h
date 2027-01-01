#pragma once
// Names on stderr the solids of a STEP file that are left out as a record of them leads back to itself, or as they are
// over a limit, for the conversions that give back a number and no reasons.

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
        if (r.circular_solid().empty() && r.over_limit_solid().empty())
            return false;
        const std::lock_guard<std::mutex> lock(mutex_);
        // One that several threads share the faces of may be left out for both, and is named once.
        if (!r.circular_solid().empty()) {
            over_limit_.erase(id);
            solids_.emplace(id, r.circular_solid());
        } else if (!solids_.count(id)) {
            over_limit_.emplace(id, r.over_limit_solid());
        }
        return true;
    }
    // The solid is over a limit that only all of its faces together tell.
    void add_over_limit(long id, std::string solid) {
        const std::lock_guard<std::mutex> lock(mutex_);
        if (!solids_.count(id))
            over_limit_.emplace(id, std::move(solid));
    }
    bool has(long id) const {
        return solids_.count(id) > 0 || over_limit_.count(id) > 0;
    }
    void report(const char *output, size_t total) {
        name(solids_, "refer to themselves", output, total);
        name(over_limit_, "are over a limit", output, total);
    }

private:
    std::mutex mutex_;
    using Solids = std::map<long, std::string>;
    Solids solids_, over_limit_;

    static void name(Solids &solids, const char *what, const char *output, size_t total) {
        constexpr size_t MAX_NAMED = 20;
        std::string named;
        size_t n = 0;
        for (auto it = solids.begin(); it != solids.end() && n < MAX_NAMED; ++it, ++n)
            named += (n ? ", " : "") + it->second;
        if (n)
            std::fprintf(stderr, "[STEP-DROPPED] %zu of %zu solids %s and are NOT in %s: %s%s\n", solids.size(), total,
                         what, output, named.c_str(), solids.size() > n ? ", ..." : "");
        solids.clear();
    }
};

} // namespace adacpp::step
