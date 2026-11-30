// The SIN record index (sin_index.h) as a standalone embind module for the browser.
//
// The host hands over the file's size and a synchronous `read(offset, length) -> Uint8Array`
// (in the viewer: the source's OPFS copy, read through a FileSystemSyncAccessHandle), and gets
// the index bytes back -- the fea.sin_index.bin a range-streamed adapy open would write. The file
// is never held whole: the builder reads 1 MiB pages through its own page cache.
//
//   const m = await createAdacppSin();
//   const r = m.buildSinIndex(size, (offset, length) => bytes);
//   if (r.ok) r.bytes  // Uint8Array, the index
//   else r.error       // why not (the Python open would have raised too)
#include <emscripten/bind.h>
#include <emscripten/val.h>

#include <cstdint>
#include <exception>
#include <stdexcept>
#include <string>

#include "sin_index.h"

using emscripten::typed_memory_view;
using emscripten::val;

namespace {

// Reads through the host's callback, copying each returned Uint8Array into wasm memory.
class JsReader final : public adacpp::fea::sin::PageReader {
public:
    JsReader(double size, val read) : size_(static_cast<uint64_t>(size)), read_(std::move(read)) {}

    uint64_t size() const override {
        return size_;
    }

    void read(uint64_t offset, std::size_t length, uint8_t *out) override {
        val bytes = read_(static_cast<double>(offset), static_cast<double>(length));
        const auto got = bytes["length"].as<std::size_t>();
        if (got != length) {
            throw std::runtime_error(
                "read of " + std::to_string(length) + " bytes at " + std::to_string(offset) + " returned " +
                std::to_string(got)
            );
        }
        // A view on this module's memory, filled from the host's array in one copy.
        val(typed_memory_view(length, out)).call<void>("set", bytes);
    }

private:
    uint64_t size_;
    val read_;
};

val build_sin_index(double size, val read) {
    val result = val::object();
    try {
        JsReader reader(size, std::move(read));
        const auto bytes = adacpp::fea::sin::build_index(reader);
        // A copy the host owns: a view on module memory would move when the heap grows.
        result.set("bytes", val::global("Uint8Array").new_(typed_memory_view(bytes.size(), bytes.data())));
        result.set("ok", true);
    } catch (const std::exception &e) {
        result.set("ok", false);
        result.set("error", std::string(e.what()));
    }
    return result;
}

std::string version() {
#ifdef ADACPP_VERSION
    return ADACPP_VERSION;
#else
    return "dev";
#endif
}

} // namespace

EMSCRIPTEN_BINDINGS(adacpp_sin) {
    emscripten::function("buildSinIndex", &build_sin_index);
    emscripten::function("version", &version);
}
