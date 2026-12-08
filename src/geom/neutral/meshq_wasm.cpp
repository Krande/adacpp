// embind entry point for the per-element mesh quality inspector (mesh_quality.h).
//
// A standalone module, independent of Pyodide: header-only arithmetic, no OCCT, no Python. The
// browser's mesh inspector calls the same code as the worker's `adacpp.cad.mesh_quality`.
//
// JS (ES module):
//     import createAdacppMeshq from "./adacpp_meshq.js";
//     const m = await createAdacppMeshq();          // locateFile: see wasm-types/README.md
//     const q = m.meshQuality(nodes, conn, "hex20");
//     // nodes: Float64Array (x, y, z per node); conn: Int32Array (0-based node indices,
//     //        nodes-per-element per element, gmsh node order)
//     // etype: "hex8" | "hex20" | "wedge6" | "wedge15" | "tet4" | "tet10"
//     // q: {sj: Float64Array, ar: Float64Array, inverted: Uint8Array}, one entry per element
//     m.elementTypes();                              // the etype strings this build knows
// Bad input (unknown etype, conn length not a multiple of the element's node count, an index out
// of range) throws a JS Error carrying the message.
#include <cstdint>
#include <stdexcept>
#include <string>
#include <vector>

#include <emscripten/bind.h>
#include <emscripten/val.h>

#include "mesh_quality.h"

namespace {

template <typename T> emscripten::val to_typed(const char *ctor, const std::vector<T> &v) {
    return emscripten::val::global(ctor).new_(emscripten::typed_memory_view(v.size(), v.data()));
}

emscripten::val mesh_quality_js(emscripten::val nodes_val, emscripten::val conn_val, std::string etype) {
    try {
        const std::vector<double> nodes = emscripten::convertJSArrayToNumberVector<double>(nodes_val);
        const std::vector<int32_t> conn = emscripten::convertJSArrayToNumberVector<int32_t>(conn_val);
        if (nodes.size() % 3)
            throw std::invalid_argument("nodes length is not a multiple of 3");
        adacpp::meshq::Quality q =
            adacpp::meshq::mesh_quality(nodes.data(), nodes.size() / 3, conn.data(), conn.size(), etype);
        emscripten::val out = emscripten::val::object();
        out.set("sj", to_typed("Float64Array", q.sj));
        out.set("ar", to_typed("Float64Array", q.ar));
        out.set("inverted", to_typed("Uint8Array", q.inverted));
        return out;
    } catch (const std::exception &e) {
        emscripten::val::global("Error").new_(std::string(e.what())).throw_();
    }
    return emscripten::val::undefined();
}

emscripten::val element_types() {
    emscripten::val a = emscripten::val::array();
    for (const char *t : {"hex8", "hex20", "wedge6", "wedge15", "tet4", "tet10"})
        a.call<void>("push", std::string(t));
    return a;
}

} // namespace

EMSCRIPTEN_BINDINGS(adacpp_meshq) {
    emscripten::function("meshQuality", &mesh_quality_js);
    emscripten::function("elementTypes", &element_types);
}
