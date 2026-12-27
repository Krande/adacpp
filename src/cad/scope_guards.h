#pragma once
// What a file conversion has open or on disk when an exception ends it: taken back when the scope ends.

#include <cstdio>
#include <filesystem>
#include <string>
#include <system_error>
#include <utility>

namespace adacpp {

// Removes a private temp directory when the scope ends, by an exception too. Not `owned` (the caller's
// own directory): nothing.
struct TempDirGuard {
    std::string path;
    bool owned;
    explicit TempDirGuard(std::string p, bool own = true) : path(std::move(p)), owned(own) {}
    TempDirGuard(const TempDirGuard &) = delete;
    TempDirGuard &operator=(const TempDirGuard &) = delete;
    ~TempDirGuard() {
        std::error_code ec;
        if (owned && !path.empty())
            std::filesystem::remove_all(path, ec);
    }
};

// An output file that is written while the input is still being read: closed and removed when the scope
// ends before the writer has closed it itself and set `fp` to null, so an error leaves no half file.
// Only a regular file is removed: not a pipe or a device, nor a link such as /dev/stdout.
struct OutputFileGuard {
    std::FILE *&fp;
    std::string path;
    OutputFileGuard(std::FILE *&f, std::string p) : fp(f), path(std::move(p)) {}
    OutputFileGuard(const OutputFileGuard &) = delete;
    OutputFileGuard &operator=(const OutputFileGuard &) = delete;
    ~OutputFileGuard() {
        if (!fp)
            return;
        std::fclose(fp);
        std::error_code ec;
        if (std::filesystem::is_regular_file(std::filesystem::symlink_status(path, ec)))
            std::filesystem::remove(path, ec);
    }
};

} // namespace adacpp
