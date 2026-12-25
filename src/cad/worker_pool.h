#pragma once
// Run one worker function on several threads, and bring an exception a worker throws back to the caller.
//
// An exception that leaves a std::thread's function ends the process (std::terminate), and so does one
// on the calling thread while the pool's threads are still joinable. The streaming converters resolve
// their file on such pools, so a file that cannot be read (a Part-21 record nested too deeply, for one)
// has to be able to fail there without taking the process with it.

#include <atomic>
#include <cstddef>
#include <exception>
#include <limits>
#include <mutex>
#include <thread>
#include <vector>

namespace adacpp {

// Run worker(0) on this thread and worker(1) .. worker(nthreads - 1) on threads of their own, and wait
// for all of them. The workers take their items off `next`; when one throws, `next` moves past every
// item count, so that the others stop after the item they are on, and the first exception is rethrown
// here once every thread has been joined.
template <class Worker> void run_workers(int nthreads, std::atomic<size_t> &next, Worker &worker) {
    std::exception_ptr error;
    std::mutex mu;
    auto guarded = [&](int t) {
        try {
            worker(t);
        } catch (...) {
            std::lock_guard<std::mutex> lk(mu);
            if (!error)
                error = std::current_exception();
            next.store(std::numeric_limits<size_t>::max() / 2);
        }
    };
    std::vector<std::thread> pool;
    pool.reserve(nthreads > 1 ? (size_t) nthreads - 1 : 0);
    for (int t = 1; t < nthreads; ++t)
        pool.emplace_back(guarded, t);
    guarded(0);
    for (std::thread &th : pool)
        th.join();
    if (error)
        std::rethrow_exception(error);
}

} // namespace adacpp
