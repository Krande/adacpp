// Batch per-plate split for the hex-sweep partition: every plate split on its own by its own cut
// tools (sweep_cut's per-cell path: exact split, fuzzy split, fill-and-re-cut, then the tools in
// halves), plates in parallel. Plates are independent shapes, so the workers share nothing but the
// result slots. Under emscripten (or with threads <= 1) it runs serially.
#pragma once

#include "sweep_cut.h"

#include <atomic>
#include <chrono>
#include <string>
#include <vector>
#ifndef __EMSCRIPTEN__
#include <thread>
#endif

namespace adacpp::sweepcut {

struct PlateSplit {
    std::string brep;     // the split plate (BREP text); the input when the split was rejected
    bool ok = false;      // volume kept (relative 1e-6) and a result written
    int cells = 0;        // solids in the result
    int tools_failed = 0; // tools left out
    double seconds = 0.0;
    std::string note; // warnings of the split
};

inline std::vector<PlateSplit> split_plates(const std::vector<std::string> &bodies,
                                            const std::vector<std::vector<std::array<double, 9>>> &lines,
                                            const std::vector<std::vector<std::array<double, 12>>> &arcs,
                                            int threads = 0) {
    const size_t n = bodies.size();
    if (lines.size() != n || arcs.size() != n)
        throw std::invalid_argument("split_plates: one list of lines and of arcs per body");
    std::vector<PlateSplit> out(n);
    auto one = [&](size_t i) {
        auto t0 = std::chrono::steady_clock::now();
        PlateSplit &r = out[i];
        r.brep = bodies[i];
        if (lines[i].empty() && arcs[i].empty()) {
            r.ok = true;
            r.cells = 1;
        } else {
            try {
                Result s = sweep_cut({bodies[i]}, lines[i], arcs[i], 0.0, 0, 0.0, true, true, true);
                const double v0 = s.body_volume_in.empty() ? 0.0 : s.body_volume_in[0];
                const double v1 = s.body_volume_out.empty() ? 0.0 : s.body_volume_out[0];
                r.note = s.warnings;
                r.tools_failed = s.tools_failed;
                if (v0 > 0.0 && std::abs(v1 - v0) <= 1e-6 * v0) {
                    r.brep = s.brep;
                    r.ok = true;
                    r.cells = static_cast<int>(s.owners.size());
                } else {
                    r.note +=
                        "[split_plates] rejected: volume " + std::to_string(v0) + " -> " + std::to_string(v1) + "\n";
                }
            } catch (const std::exception &e) {
                r.note += std::string("[split_plates] failed: ") + e.what() + "\n";
            } catch (const Standard_Failure &e) {
                r.note += std::string("[split_plates] failed: ") + e.GetMessageString() + "\n";
            }
        }
        r.seconds = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
    };
#ifdef __EMSCRIPTEN__
    (void) threads;
    for (size_t i = 0; i < n; ++i)
        one(i);
#else
    int nt = threads > 0 ? threads : static_cast<int>(std::thread::hardware_concurrency());
    if (nt <= 1 || n <= 1) {
        for (size_t i = 0; i < n; ++i)
            one(i);
    } else {
        // longest first is decided by the caller's order; workers pull the next plate
        std::atomic<size_t> next{0};
        std::vector<std::thread> pool;
        for (int t = 0; t < nt && t < static_cast<int>(n); ++t)
            pool.emplace_back([&]() {
                for (size_t i = next.fetch_add(1); i < n; i = next.fetch_add(1))
                    one(i);
            });
        for (auto &th : pool)
            th.join();
    }
#endif
    return out;
}

} // namespace adacpp::sweepcut
