// A Sesam SIN result file's record index ("ASIX", the fea.sin_index.bin artefact), built from random-access
// reads of the file: the open a range-streamed reader makes (adapy's sin_reader.SinFile over a
// PagedByteSource), then sin_index.build_index over it -- the same bytes, so a reader opens the SIN from the
// index instead of walking it.
//
// The file is read through a PageReader: natively the whole file in memory (BufferReader), in the browser
// pages of a local copy. Standard C++ only; the core makes no OS call. Errors are exceptions (where the
// Python open raises, so does this; no index is written then).
#pragma once

#include <cstddef>
#include <cstdint>
#include <optional>
#include <string>
#include <vector>

namespace adacpp::fea::sin {

// Random-access reads of a file of `size()` bytes.
class PageReader {
public:
    virtual ~PageReader() = default;
    virtual uint64_t size() const = 0;
    // Copy [offset, offset + length) into `out`. Only called for ranges inside the file.
    virtual void read(uint64_t offset, std::size_t length, uint8_t *out) = 0;
    // The whole file when it is in memory (reads then skip the page cache); nullptr otherwise.
    virtual const uint8_t *data() const {
        return nullptr;
    }
};

// A file held in memory.
class BufferReader final : public PageReader {
public:
    BufferReader(const uint8_t *data, std::size_t size) : data_(data), size_(size) {}
    uint64_t size() const override {
        return size_;
    }
    void read(uint64_t offset, std::size_t length, uint8_t *out) override;
    const uint8_t *data() const override {
        return data_;
    }

private:
    const uint8_t *data_;
    std::size_t size_;
};

struct IndexOptions {
    // Bytes of page cache over a reader without data() (whole 1 MiB pages, least recently used evicted).
    std::size_t page_cache_bytes = 64u << 20;
    // The index's default_iref when the caller has made another superelement the active one (an assembly
    // read merges every superelement, selecting each in turn); otherwise the open's default.
    std::optional<std::optional<int64_t>> default_iref;
};

// The index bytes sin_index.build_index writes for the file, opened as a range source would open it.
std::vector<uint8_t> build_index(PageReader &reader, const IndexOptions &options = {});

// SHA-256 of `n` bytes as 64 lowercase hex digits (the index's source identity).
std::string sha256_hex(const uint8_t *data, std::size_t n);

} // namespace adacpp::fea::sin
