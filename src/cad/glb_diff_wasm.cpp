// embind entry point for the in-browser GLB diff (mirrors cad_wasm.cpp's no-pyodide step→glb module).
// Reuses the portable diff core (summarize_glb_buf + diff_summaries + write_overlay_glb) from
// glb_diff_native.h — no tinygltf, just nlohmann json + meshoptimizer, both already in the wasm build.
// The disk-spill path is #ifndef __EMSCRIPTEN__'d out, so wasm decodes meshopt bufferViews in RAM.
//
// JS: const m = await createAdacppGlbDiff();
//     const { ops, removed, added, counts, overlay, error } = m.diffGlb(sceneU8, refU8, "byName", 1e-3, 0xD50000FF);
//     // ops: [[node_id, status], ...]  status 0=unchanged 1=added 2=removed 3=modified
//     // counts: {added, removed, modified, unchanged};  overlay: Uint8Array (red ref-only GLB)

#include <exception>
#include <string>
#include <unordered_set>
#include <vector>

#include <emscripten/bind.h>
#include <emscripten/val.h>

#include "../diff/glb_diff_native.h"

using namespace adacpp::gdiff;

namespace {

emscripten::val to_u8(const std::string &bytes) {
    return emscripten::val::global("Uint8Array")
        .new_(emscripten::typed_memory_view(bytes.size(), (const unsigned char *) bytes.data()));
}

emscripten::val error_val(const std::exception &e) {
    emscripten::val out = emscripten::val::object();
    out.set("error", std::string(e.what()));
    return out;
}

std::vector<unsigned char> glb_bytes(const emscripten::val &arr) {
    // One bulk copy into the heap (TypedArray.set), not element by element: a GLB is megabytes.
    const std::size_t n = arr["length"].as<std::size_t>();
    std::vector<unsigned char> bytes(n);
    emscripten::val(emscripten::typed_memory_view(n, bytes.data())).call<void>("set", arr);
    return bytes;
}

emscripten::val id_array(const std::vector<std::string> &ids) {
    emscripten::val a = emscripten::val::array();
    for (const std::string &id : ids)
        a.call<void>("push", id);
    return a;
}

// Diff two GLBs (Uint8Array each). Returns {ops, removed, added, counts, overlay} — the same fields as the
// Python glb_diff — or {error} for an unknown mode, a tolerance that isn't a finite number or a malformed
// GLB. The scene GLB is summarised once,
// the ref twice (summary + the removed-overlay re-scan) — geometry is never fully held: one node's
// decode at a time, exactly like the native path (sans mmap; the input buffer is already in heap).
emscripten::val diff_glb(emscripten::val scene_arr, emscripten::val ref_arr, const std::string &mode_s, double tol,
                         unsigned int overlay_rgba) {
    try {
        const Mode mode = parse_mode(mode_s);
        match_distance(tol); // refuses one that isn't a finite number, before the GLBs are read
        const std::vector<unsigned char> scene = glb_bytes(scene_arr);
        const std::vector<unsigned char> ref = glb_bytes(ref_arr);

        std::vector<ElementSummary> ss = summarize_glb_buf(scene.data(), scene.size());
        std::vector<ElementSummary> rs = summarize_glb_buf(ref.data(), ref.size());
        DiffResult res = diff_summaries(ss, rs, mode, tol);

        std::string overlay;
        if (!res.removed_node_ids.empty()) {
            std::unordered_set<std::string> keep(res.removed_node_ids.begin(), res.removed_node_ids.end());
            std::vector<float> tris;
            summarize_glb_buf(ref.data(), ref.size(), &keep, &tris);
            overlay = write_overlay_glb(tris, overlay_rgba);
        }

        emscripten::val out = emscripten::val::object();
        emscripten::val ops = emscripten::val::array();
        for (const DiffOp &o : res.ops) {
            emscripten::val op = emscripten::val::array();
            op.call<void>("push", o.node_id);
            op.call<void>("push", (int) o.status);
            ops.call<void>("push", op);
        }
        out.set("ops", ops);
        out.set("removed", id_array(res.removed_node_ids));
        out.set("added", id_array(res.added_node_ids));
        emscripten::val counts = emscripten::val::object();
        counts.set("added", res.n_added);
        counts.set("removed", res.n_removed);
        counts.set("modified", res.n_modified);
        counts.set("unchanged", res.n_unchanged);
        out.set("counts", counts);
        out.set("overlay", to_u8(overlay));
        return out;
    } catch (const std::exception &e) {
        return error_val(e);
    }
}

} // namespace

EMSCRIPTEN_BINDINGS(adacpp_glb_diff) {
    emscripten::function("diffGlb", &diff_glb);
}
