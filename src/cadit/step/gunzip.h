#pragma once
// Inflating gzip-compressed STEP / IFC text. gzip is not seekable, so a compressed file is inflated whole into memory
// and indexed there. How far is limited: gzip holds up to about 1,000 times its own size, and a regular file really
// comes near that, so a small file can ask for more memory than there is.

#include <algorithm>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <fstream>
#include <new>
#include <stdexcept>
#include <string>
#include <string_view>
#include <utility>

#include "../../cad/effective_concurrency.h" // detail::self_cgroup_v2_path
#include "../../cad/posix_compat.h"

#ifdef ADACPP_HAVE_ZLIB
#include <zlib.h>
#endif

namespace adacpp::step {

// The memory this process can have: the machine's, or the limit of a control group it is in if that is lower. 0 where
// it can't be told.
inline uint64_t memory_allowed() {
    uint64_t least = 0;
    const auto take = [&least](uint64_t bytes) {
        if (bytes > 0 && (least == 0 || bytes < least))
            least = bytes;
    };
#if defined(_WIN32)
    MEMORYSTATUSEX status{};
    status.dwLength = sizeof(status);
    if (GlobalMemoryStatusEx(&status))
        take(status.ullTotalPhys);
#elif !defined(__EMSCRIPTEN__)
    const long pages = ::sysconf(_SC_PHYS_PAGES), page = ::sysconf(_SC_PAGESIZE);
    if (pages > 0 && page > 0)
        take((uint64_t) pages * (uint64_t) page);
    const auto take_file = [&take](const std::string &path) {
        uint64_t bytes = 0;
        if (std::ifstream(path) >> bytes) // "max": no limit here
            take(bytes);
    };
    // Every group from the process's own up to the root holds.
    std::string group = adacpp::detail::self_cgroup_v2_path();
    for (;;) {
        take_file("/sys/fs/cgroup" + group + "/memory.max");
        if (group.empty())
            break;
        group.resize(std::min(group.size() - 1, group.rfind('/')));
    }
    take_file("/sys/fs/cgroup/memory/memory.limit_in_bytes"); // version 1
#endif
    return least;
}

// How many bytes of text a compressed input may hold. The default is half of the memory the process can have, as the
// text takes up to twice its size while it grows, and its index more than half as much again; at most 64 GiB. The
// environment variable ADACPP_GUNZIP_MAX_MB sets another limit, in MiB.
inline uint64_t gunzip_limit_bytes() {
    // NOLINTNEXTLINE(concurrency-mt-unsafe): nothing here writes the environment
    if (const char *e = std::getenv("ADACPP_GUNZIP_MAX_MB")) {
        char *end = nullptr;
        const long long mb = std::strtoll(e, &end, 10);
        if (end != e && mb > 0)
            return (uint64_t) std::min(mb, 1LL << 40) << 20;
    }
    const uint64_t most = 64ull << 30, memory = memory_allowed();
    return memory > 0 ? std::min(most, memory / 2) : most;
}

// The text of the gzip file that next() hands over in parts, each below 4 GiB (what zlib counts in), and an empty one
// at the end: of all its members, one after the other (RFC 1952), as compressors that work in blocks or in parallel
// write them. Zeros behind a member are padding; other bytes that begin no member are left out, and named on stderr.
// `name` is what the messages call the input.
template <class Next> std::string gunzip(Next &&next, const std::string &name, uint64_t limit = gunzip_limit_bytes()) {
#ifdef ADACPP_HAVE_ZLIB
    struct Stream : z_stream {
        Stream() : z_stream{} {
            if (inflateInit2(this, 15 + 16) != Z_OK) // 15 window bits + 16 => gzip header
                throw std::bad_alloc();
        }
        Stream(const Stream &) = delete;
        Stream &operator=(const Stream &) = delete;
        ~Stream() {
            inflateEnd(this);
        }
    } zs;
    std::string out;
    char tmp[1u << 16];
    uint64_t taken = 0;
    const auto more = [&] { // whether there is a byte to read
        if (zs.avail_in == 0) {
            const std::string_view part = next();
            zs.next_in = (Bytef *) part.data();
            zs.avail_in = (uInt) part.size();
            taken += part.size();
        }
        return zs.avail_in > 0;
    };
    const auto cut_off = [&] {
        return std::runtime_error(name + " is gzip-compressed and cut off: it ends after " + std::to_string(taken) +
                                  " bytes, in the middle of the compressed data");
    };
    // Goes on to the next member, if there is one. Its header can be split between two parts.
    const auto next_member = [&] {
        while (more() && *zs.next_in == 0)
            ++zs.next_in, --zs.avail_in;
        if (!more())
            return false;
        const uint64_t rest_at = taken - zs.avail_in;
        if (*zs.next_in == 0x1f) {
            ++zs.next_in, --zs.avail_in;
            if (!more())
                throw cut_off();
            if (*zs.next_in == 0x8b) { // zlib gets the byte before it from here
                Bytef first = 0x1f, none = 0;
                Bytef *const at = zs.next_in;
                const uInt left = zs.avail_in;
                inflateReset(&zs);
                zs.next_in = &first;
                zs.avail_in = 1;
                zs.next_out = &none;
                zs.avail_out = 1;
                inflate(&zs, Z_NO_FLUSH);
                zs.next_in = at;
                zs.avail_in = left;
                return true;
            }
        }
        while (more())
            zs.avail_in = 0;
        std::fprintf(stderr, "%s has %llu bytes at byte %llu, behind its compressed data, that are not gzip: ignored\n",
                     name.c_str(), (unsigned long long) (taken - rest_at), (unsigned long long) rest_at);
        return false;
    };
    for (int ret = Z_OK; ret != Z_STREAM_END || next_member();) {
        if (!more())
            throw cut_off();
        zs.next_out = (Bytef *) tmp;
        zs.avail_out = sizeof(tmp);
        ret = inflate(&zs, Z_NO_FLUSH);
        if (ret == Z_MEM_ERROR)
            throw std::bad_alloc();
        if (ret != Z_OK && ret != Z_STREAM_END && ret != Z_BUF_ERROR) // Z_BUF_ERROR: needs the next part
            throw std::runtime_error(name + " is gzip-compressed and damaged, at byte " +
                                     std::to_string(taken - zs.avail_in) + ": " +
                                     (zs.msg ? zs.msg : "it can't be inflated"));
        const size_t got = sizeof(tmp) - zs.avail_out;
        if (out.size() + got > limit)
            throw std::runtime_error(name + " is gzip-compressed and holds too much text: inflating stopped at " +
                                     std::to_string(out.size() + got) + " bytes, the limit is " +
                                     std::to_string(limit) + " (ADACPP_GUNZIP_MAX_MB sets it, in MiB)");
        out.append(tmp, got);
    }
    return out;
#elif defined(__EMSCRIPTEN__)
    (void) next, (void) name, (void) limit;
    return {}; // the browser modules take it as a file without records
#else
    (void) next, (void) limit;
    throw std::runtime_error(name + " is gzip-compressed, and this build can't inflate it");
#endif
}

// Hands over what lies in memory, in parts.
inline auto parts_of(std::string_view data, size_t part = (size_t) 1 << 30) {
    return [data, part]() mutable {
        const std::string_view head = data.substr(0, part);
        data.remove_prefix(head.size());
        return head;
    };
}

// gzip magic (RFC 1952). A .ifc/.stp may be gzip-compressed on disk.
inline bool is_gzip(const char *d, size_t n) {
    return n >= 2 && (unsigned char) d[0] == 0x1f && (unsigned char) d[1] == 0x8b;
}

// The text of a compressed file, inflated while it is read. Kept out of the function that calls it, which holds the
// scan of plain files as well.
#if defined(__GNUC__)
[[gnu::noinline]]
#endif
inline std::string gunzip_file(int fd, const std::string &name) {
    std::string part;
    size_t at = 0;
    const auto next = [&]() -> std::string_view {
        part.resize(1u << 20);
        const ssize_t r = ::pread(fd, part.data(), part.size(), (off_t) at);
        if (r < 0) // not the end: what is missing could be whole members
            throw std::runtime_error(name + " can't be read, at byte " + std::to_string(at));
        part.resize((size_t) r);
        at += part.size();
        return part;
    };
    return gunzip(next, name);
}

// `data`, inflated if it is gzip-compressed.
inline std::string inflated(std::string data, const std::string &name) {
    return is_gzip(data.data(), data.size()) ? gunzip(parts_of(data), name) : std::move(data);
}

} // namespace adacpp::step
